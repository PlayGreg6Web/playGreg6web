#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_uniform_home_share.h"
#include "gpu/dxbc_input_signature.h"
#include "gpu/gpu_va_watch.h"
#include "gpu/int_storage_redirect.h"
#include "gpu/mesh_pso_dump.h"
#include "gpu/pipeline_draw_table.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/reloc_eviction_policy.h"
#include "gpu/root_descriptor_reloc.h"
#include "gpu/small_texture_pool.h"
#include "gpu/storage_block_diff.h"
#include "gpu/streamed_texture_residency.h"
#include "gpu/texture_band_upload.h"
#include "gpu/texture_budget.h"
#include "gpu/upload_diff_helpers.h"
#include "gpu/wide_storage_coalesce.h"
#include "gpu/xbox_embedded_native.h"

#include <optional>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "gpu/gfx10_detile.h"
#include "os/guest_window.h"
#include "os/host_alloc_tags.h"
#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"
#include "os/thread_spans.h"
#include "os/os_shim.h"
#include "os/win32_kernel.h"
#include "os/vmem.h"
#include "os/surface_blocks.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"

namespace playgta6::gpu::d3d12_guest {

namespace {

// A texture known only by a view at an address (Device::ensure_address_texture): the first 64 KiB
// of its memory, read through the CPU window.
struct ViewProbe {
    uint64_t cpu = 0;
    uint64_t len = 0;
    bool seen_data = false;
};

struct TextureProbe {
    std::mutex mutex;
    std::vector<Resource*> textures;
    size_t cursor = 0;
    uint64_t with_data = 0;
    std::vector<ViewProbe> views;
    size_t view_cursor = 0;
    uint64_t views_with_data = 0;
};

TextureProbe& texture_probe() {
    static TextureProbe p;
    return p;
}

constexpr uint64_t kShadowPage = 4096;

constexpr uint64_t kMaxWriteChunk = 1u << 20;
constexpr uint64_t kMaxShaderBytes = 64u << 20;
constexpr uint32_t kMaxInputElements = 32;

std::string hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof(b), "0x%" PRIx64, v);
    return b;
}

constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

// Block geometry of a WebGPU host texture format (used when zero-filling reused pooled host
// textures whose DXGI format was promoted to a wider WebGPU format, e.g. A8_UNORM -> rgba8unorm
// or R16_UNORM -> r32float, so WriteTexture bytes_per_row matches the host format).
DxgiFormatLayout wgpu_format_block_layout(pso::WgpuTextureFormat format) noexcept {
    using F = pso::WgpuTextureFormat;
    auto uncomp = [](uint32_t bpp) noexcept { return DxgiFormatLayout{bpp, 1u, 1u, 1u, true}; };
    auto bc = [](uint32_t bpb) noexcept { return DxgiFormatLayout{bpb, 4u, 4u, 1u, true}; };
    switch (format) {
        case F::R8Unorm:
        case F::R8Snorm:
        case F::R8Uint:
        case F::R8Sint:
        case F::Stencil8:
            return uncomp(1u);
        case F::R16Unorm:
        case F::R16Snorm:
        case F::R16Uint:
        case F::R16Sint:
        case F::R16Float:
        case F::Rg8Unorm:
        case F::Rg8Snorm:
        case F::Rg8Uint:
        case F::Rg8Sint:
        case F::Depth16Unorm:
            return uncomp(2u);
        case F::R32Uint:
        case F::R32Sint:
        case F::R32Float:
        case F::Rg16Unorm:
        case F::Rg16Snorm:
        case F::Rg16Uint:
        case F::Rg16Sint:
        case F::Rg16Float:
        case F::Rgba8Unorm:
        case F::Rgba8UnormSrgb:
        case F::Rgba8Snorm:
        case F::Rgba8Uint:
        case F::Rgba8Sint:
        case F::Bgra8Unorm:
        case F::Bgra8UnormSrgb:
        case F::Rgb9e5Ufloat:
        case F::Rgb10a2Uint:
        case F::Rgb10a2Unorm:
        case F::Rg11b10Ufloat:
        case F::Depth24Plus:
        case F::Depth24PlusStencil8:
        case F::Depth32Float:
            return uncomp(4u);
        case F::Rg32Uint:
        case F::Rg32Sint:
        case F::Rg32Float:
        case F::Rgba16Unorm:
        case F::Rgba16Snorm:
        case F::Rgba16Uint:
        case F::Rgba16Sint:
        case F::Rgba16Float:
        case F::Depth32FloatStencil8:
            return uncomp(8u);
        case F::Rgba32Uint:
        case F::Rgba32Sint:
        case F::Rgba32Float:
            return uncomp(16u);
        case F::Bc1RgbaUnorm:
        case F::Bc1RgbaUnormSrgb:
        case F::Bc4RUnorm:
        case F::Bc4RSnorm:
            return bc(8u);
        case F::Bc2RgbaUnorm:
        case F::Bc2RgbaUnormSrgb:
        case F::Bc3RgbaUnorm:
        case F::Bc3RgbaUnormSrgb:
        case F::Bc5RgUnorm:
        case F::Bc5RgSnorm:
        case F::Bc6hRgbUfloat:
        case F::Bc6hRgbFloat:
        case F::Bc7RgbaUnorm:
        case F::Bc7RgbaUnormSrgb:
            return bc(16u);
        default:
            return DxgiFormatLayout{};
    }
}

bool heap_cpu_visible(const GuestHeapProperties& p) {
    if (p.Type == HeapType::Upload || p.Type == HeapType::Readback) {
        return true;
    }
    // CUSTOM: CPUPageProperty 2 WRITE_COMBINE / 3 WRITE_BACK are CPU accessible.
    return p.Type == HeapType::Custom && (p.CPUPageProperty == 2 || p.CPUPageProperty == 3);
}

uint32_t full_mip_count(const GuestResourceDesc& d) {
    uint64_t m = std::max<uint64_t>({d.Width, d.Height,
                                     d.Dimension == ResourceDimension::Texture3D ? d.DepthOrArraySize : 1u});
    uint32_t n = 1;
    while (m > 1) {
        m >>= 1;
        ++n;
    }
    return n;
}

float f32(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint64_t u64_at(const uint32_t* u, size_t i) {
    return uint64_t{u[i]} | (uint64_t{u[i + 1]} << 32);
}

// Formats WebGPU allows STORAGE_BINDING for: the core set, plus the "texture-formats-tier1" set
// and BGRA8 with "bgra8unorm-storage". Both texture creation paths (committed/placed resources and
// address-only textures) gate STORAGE_BINDING through this one predicate.
bool storage_capable(pso::WgpuTextureFormat f, uint32_t features) {
    using F = pso::WgpuTextureFormat;
    switch (f) {
        case F::Rgba8Unorm: case F::Rgba8Snorm: case F::Rgba8Uint: case F::Rgba8Sint:
        case F::Rgba16Uint: case F::Rgba16Sint: case F::Rgba16Float:
        case F::R32Uint: case F::R32Sint: case F::R32Float:
        case F::Rg32Uint: case F::Rg32Sint: case F::Rg32Float:
        case F::Rgba32Uint: case F::Rgba32Sint: case F::Rgba32Float:
            return true;
        case F::R8Unorm: case F::R8Snorm: case F::R8Uint: case F::R8Sint:
        case F::Rg8Unorm: case F::Rg8Snorm: case F::Rg8Uint: case F::Rg8Sint:
        case F::R16Unorm: case F::R16Snorm: case F::R16Uint: case F::R16Sint: case F::R16Float:
        case F::Rg16Unorm: case F::Rg16Snorm: case F::Rg16Uint: case F::Rg16Sint: case F::Rg16Float:
        case F::Rgba16Unorm: case F::Rgba16Snorm:
        case F::Rgb10a2Uint: case F::Rgb10a2Unorm: case F::Rg11b10Ufloat:
            return (features & pso::WgpuFeature::TextureFormatsTier1) != 0;
        case F::Bgra8Unorm:
            return (features & pso::WgpuFeature::Bgra8UnormStorage) != 0;
        default:
            return false;
    }
}

// WebGPU forbids STORAGE_BINDING on *-srgb base textures. When a single-sample sRGB texture
// requests ALLOW_UNORDERED_ACCESS and its linear sibling supports STORAGE_BINDING under `features`,
// lower the host texture's base format to the linear sibling (listing the *-srgb sibling in
// view_formats so RTV/SRV/Present paths view it as sRGB while UAVs bind the linear base natively).
pso::WgpuTextureFormat storage_base_format(pso::WgpuTextureFormat mapped, bool allow_uav, uint32_t sample_count,
                                           uint32_t features) {
    if (!allow_uav || sample_count > 1 || storage_capable(mapped, features) || !bridge::is_srgb_format(mapped)) {
        return mapped;
    }
    const pso::WgpuTextureFormat linear = pso::srgb_sibling(mapped);
    if (linear != pso::WgpuTextureFormat::Undefined && storage_capable(linear, features)) {
        return linear;
    }
    return mapped;
}

// Renderable float/color and narrow integer formats that lack STORAGE_BINDING when optional WebGPU
// features (texture-formats-tier1 / bgra8unorm-storage) are absent: giving a 2D UAV texture
// RenderAttachment usage lets state_bridge copy UAV results back via a lossless fullscreen render
// pass instead of dropping compute dispatches.
bool renderable_uav_fallback(pso::WgpuTextureFormat f, uint32_t features) {
    if (bridge::is_renderable_uav_int_format(f)) {
        return true;
    }
    using F = pso::WgpuTextureFormat;
    switch (f) {
        case F::Bgra8Unorm:
        case F::Bgra8UnormSrgb:
        case F::R8Unorm:
        case F::Rg8Unorm:
        case F::R16Float:
        case F::Rg16Float:
        case F::Rgb10a2Unorm:
            return true;
        case F::Rg11b10Ufloat:
            return (features & pso::WgpuFeature::Rg11b10UfloatRenderable) != 0;
        default:
            return false;
    }
}

// CPU upload wideners for DXGI formats promoted to wider WebGPU formats:
//   A8_UNORM (1B)                    -> Rgba8Unorm (4B)
//   B5G6R5_UNORM (2B)                -> Rgba8Unorm (4B)
//   B5G5R5A1_UNORM (2B)              -> Rgba8Unorm (4B)
//   B4G4R4A4_UNORM (2B)              -> Rgba8Unorm (4B)
//   R9G9B9E5_SHAREDEXP (67, 4B)      -> Rgba16Float (8B)
//   R10G10B10_7E3_A2_FLOAT (116, 4B) -> Rgba16Float (8B)
//   R10G10B10_6E4_A2_FLOAT (117, 4B) -> Rgba16Float (8B)
struct CpuWidenSpec {
    uint32_t src_bpp = 0;
    uint32_t dst_bpp = 0;
};

CpuWidenSpec cpu_widen_spec(pso::DxgiFormat from, pso::WgpuTextureFormat to) noexcept {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    if (to == F::Rgba8Unorm) {
        switch (from) {
            case D::A8_UNORM:
                return {1u, 4u};
            case D::B5G6R5_UNORM:
            case D::B5G5R5A1_UNORM:
            case D::B4G4R4A4_UNORM:
                return {2u, 4u};
            default:
                return {};
        }
    }
    if (to == F::Rgba16Float) {
        switch (from) {
            case D::R9G9B9E5_SHAREDEXP:
            case D::R10G10B10_7E3_A2_FLOAT:
            case D::R10G10B10_6E4_A2_FLOAT:
                return {4u, 8u};
            default:
                return {};
        }
    }
    return {};
}

// Lossless DXGI_FORMAT_R9G9B9E5_SHAREDEXP (67) channel -> IEEE 754 binary16.
// Value = m9 * 2^(exp5 - 15 - 9); every representable value (min 2^-24, max 65408) fits bit-exact
// in binary16 (10-bit fraction, min subnormal 2^-24, max finite 65504).
uint16_t decode_r9e5_channel_to_f16(uint32_t m9, uint32_t exp5) noexcept {
    if (m9 == 0u) {
        return 0x0000u;
    }
    uint32_t msb = 0u;
    while ((m9 >> (msb + 1u)) != 0u) {
        ++msb;
    }
    const uint32_t shifted_exp = exp5 + msb;
    if (shifted_exp >= 10u) {
        const uint32_t f16_exp = shifted_exp - 9u;  // (exp5 - 24 + msb) + 15
        const uint32_t f16_mant = (m9 & ((1u << msb) - 1u)) << (10u - msb);
        return static_cast<uint16_t>((f16_exp << 10) | f16_mant);
    }
    // Binary16 subnormal: value = frac10 * 2^-24 => frac10 = m9 << exp5.
    return static_cast<uint16_t>((m9 << exp5) & 0x3FFu);
}

// Lossless 10-bit Xbox unsigned float 7e3 (bias 3, 7-bit mantissa, 3-bit exponent, finite [0, 31.875])
// -> IEEE 754 binary16. Every non-zero 7e3 value is an exact normal binary16 (min 2^-9 > 2^-14).
uint16_t decode_7e3_to_f16(uint32_t v) noexcept {
    const uint32_t e = (v >> 7) & 0x7u;
    const uint32_t m = v & 0x7Fu;
    if (e > 0u) {
        return static_cast<uint16_t>(((e + 12u) << 10) | (m << 3));
    }
    if (m == 0u) {
        return 0x0000u;
    }
    uint32_t msb = 0u;
    while ((m >> (msb + 1u)) != 0u) {
        ++msb;
    }
    const uint32_t exp = msb + 6u;  // (msb - 9) + 15
    const uint32_t mant = (m & ((1u << msb) - 1u)) << (10u - msb);
    return static_cast<uint16_t>((exp << 10) | mant);
}

// Lossless 10-bit Xbox unsigned float 6e4 (bias 7, 6-bit mantissa, 4-bit exponent, finite [0, 508.0])
// -> IEEE 754 binary16. Every non-zero 6e4 value is an exact normal binary16 (min 2^-12 > 2^-14).
uint16_t decode_6e4_to_f16(uint32_t v) noexcept {
    const uint32_t e = (v >> 6) & 0xFu;
    const uint32_t m = v & 0x3Fu;
    if (e > 0u) {
        return static_cast<uint16_t>(((e + 8u) << 10) | (m << 4));
    }
    if (m == 0u) {
        return 0x0000u;
    }
    uint32_t msb = 0u;
    while ((m >> (msb + 1u)) != 0u) {
        ++msb;
    }
    const uint32_t exp = msb + 3u;  // (msb - 12) + 15
    const uint32_t mant = (m & ((1u << msb) - 1u)) << (10u - msb);
    return static_cast<uint16_t>((exp << 10) | mant);
}

bool widen_cpu_texels(pso::DxgiFormat from, pso::WgpuTextureFormat to, const uint8_t* src, size_t count,
                      uint8_t* dst) noexcept {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    if (src == nullptr || dst == nullptr) {
        return false;
    }
    if (from == D::A8_UNORM && to == F::Rgba8Unorm) {
        return pso::widen_a8_texels(from, to, src, count, dst);
    }
    if (to == F::Rgba8Unorm && from == D::B5G6R5_UNORM) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t px = 0;
            std::memcpy(&px, src + i * 2, 2);
            const uint8_t b5 = static_cast<uint8_t>(px & 0x1Fu);
            const uint8_t g6 = static_cast<uint8_t>((px >> 5) & 0x3Fu);
            const uint8_t r5 = static_cast<uint8_t>((px >> 11) & 0x1Fu);
            dst[i * 4 + 0] = static_cast<uint8_t>((r5 << 3) | (r5 >> 2));
            dst[i * 4 + 1] = static_cast<uint8_t>((g6 << 2) | (g6 >> 4));
            dst[i * 4 + 2] = static_cast<uint8_t>((b5 << 3) | (b5 >> 2));
            dst[i * 4 + 3] = 0xFFu;
        }
        return true;
    }
    if (to == F::Rgba8Unorm && from == D::B5G5R5A1_UNORM) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t px = 0;
            std::memcpy(&px, src + i * 2, 2);
            const uint8_t b5 = static_cast<uint8_t>(px & 0x1Fu);
            const uint8_t g5 = static_cast<uint8_t>((px >> 5) & 0x1Fu);
            const uint8_t r5 = static_cast<uint8_t>((px >> 10) & 0x1Fu);
            const uint8_t a1 = static_cast<uint8_t>((px >> 15) & 0x1u);
            dst[i * 4 + 0] = static_cast<uint8_t>((r5 << 3) | (r5 >> 2));
            dst[i * 4 + 1] = static_cast<uint8_t>((g5 << 3) | (g5 >> 2));
            dst[i * 4 + 2] = static_cast<uint8_t>((b5 << 3) | (b5 >> 2));
            dst[i * 4 + 3] = a1 != 0 ? 0xFFu : 0x00u;
        }
        return true;
    }
    if (to == F::Rgba8Unorm && from == D::B4G4R4A4_UNORM) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t px = 0;
            std::memcpy(&px, src + i * 2, 2);
            const uint8_t b4 = static_cast<uint8_t>(px & 0xFu);
            const uint8_t g4 = static_cast<uint8_t>((px >> 4) & 0xFu);
            const uint8_t r4 = static_cast<uint8_t>((px >> 8) & 0xFu);
            const uint8_t a4 = static_cast<uint8_t>((px >> 12) & 0xFu);
            dst[i * 4 + 0] = static_cast<uint8_t>((r4 << 4) | r4);
            dst[i * 4 + 1] = static_cast<uint8_t>((g4 << 4) | g4);
            dst[i * 4 + 2] = static_cast<uint8_t>((b4 << 4) | b4);
            dst[i * 4 + 3] = static_cast<uint8_t>((a4 << 4) | a4);
        }
        return true;
    }
    if (to == F::Rgba16Float && from == D::R9G9B9E5_SHAREDEXP) {
        for (size_t i = 0; i < count; ++i) {
            uint32_t px = 0;
            std::memcpy(&px, src + i * 4, 4);
            const uint32_t r9 = px & 0x1FFu;
            const uint32_t g9 = (px >> 9) & 0x1FFu;
            const uint32_t b9 = (px >> 18) & 0x1FFu;
            const uint32_t exp5 = (px >> 27) & 0x1Fu;
            const uint16_t out[4] = {
                decode_r9e5_channel_to_f16(r9, exp5),
                decode_r9e5_channel_to_f16(g9, exp5),
                decode_r9e5_channel_to_f16(b9, exp5),
                0x3C00u,  // 1.0f in IEEE 754 binary16
            };
            std::memcpy(dst + i * 8, out, 8);
        }
        return true;
    }
    if (to == F::Rgba16Float && (from == D::R10G10B10_7E3_A2_FLOAT || from == D::R10G10B10_6E4_A2_FLOAT)) {
        // Exact nearest-even binary16 values for 2-bit UNORM alpha {0, 1/3, 2/3, 1}.
        static constexpr uint16_t kA2ToHalf[4] = {0x0000u, 0x3555u, 0x3955u, 0x3C00u};
        const bool is_7e3 = from == D::R10G10B10_7E3_A2_FLOAT;
        for (size_t i = 0; i < count; ++i) {
            uint32_t px = 0;
            std::memcpy(&px, src + i * 4, 4);
            const uint32_t r10 = px & 0x3FFu;
            const uint32_t g10 = (px >> 10) & 0x3FFu;
            const uint32_t b10 = (px >> 20) & 0x3FFu;
            const uint32_t a2 = (px >> 30) & 0x3u;
            const uint16_t out[4] = {
                is_7e3 ? decode_7e3_to_f16(r10) : decode_6e4_to_f16(r10),
                is_7e3 ? decode_7e3_to_f16(g10) : decode_6e4_to_f16(g10),
                is_7e3 ? decode_7e3_to_f16(b10) : decode_6e4_to_f16(b10),
                kA2ToHalf[a2],
            };
            std::memcpy(dst + i * 8, out, 8);
        }
        return true;
    }
    return false;
}

bool widen_promoted_rows(pso::DxgiFormat from, pso::WgpuTextureFormat to, const uint8_t* src, size_t src_size,
                         uint32_t width, uint32_t rows, uint32_t slices, uint32_t src_pitch, uint64_t slice_pitch,
                         std::vector<uint8_t>* out, uint32_t* out_pitch) {
    const CpuWidenSpec spec = cpu_widen_spec(from, to);
    if (spec.src_bpp == 0 || rows == 0 || slices == 0) {
        return false;
    }
    const uint64_t src_row_bytes = uint64_t{width} * spec.src_bpp;
    const uint64_t pitch = align_up(uint64_t{width} * spec.dst_bpp, 256u);
    if (uint64_t{slices - 1} * slice_pitch + uint64_t{rows - 1} * src_pitch + src_row_bytes > src_size) {
        return false;
    }
    out->assign(static_cast<size_t>(pitch * rows * slices), 0);
    for (uint32_t z = 0; z < slices; ++z) {
        for (uint32_t r = 0; r < rows; ++r) {
            if (!widen_cpu_texels(from, to, src + z * slice_pitch + uint64_t{r} * src_pitch, width,
                                  out->data() + (uint64_t{z} * rows + r) * pitch)) {
                return false;
            }
        }
    }
    *out_pitch = static_cast<uint32_t>(pitch);
    return true;
}

uint32_t mips_or_all(uint32_t v) {
    return v == 0xFFFFFFFFu ? 0xffffu : v;
}

// Bytes of the whole console-layout surface from its base address (all mips and slices: on GFX10
// mip 0 is stored last, or inside the mip-tail block; see gfx10::MipPlacement). Returns 0 for
// D3D12 layouts 0-3 or unrecognized formats/modes.
uint64_t tiled_surface_bytes(uint32_t d3d12_layout, uint32_t dxgi_format, uint32_t width, uint32_t height,
                             uint32_t depth, uint32_t mip_levels, uint32_t array_size) noexcept {
    const gfx10::SwizzleMode mode = gfx10::decode_d3d12_layout(d3d12_layout);
    if (mode == gfx10::SwizzleMode::Unsupported ||
        (mode == gfx10::SwizzleMode::Linear && d3d12_layout != gfx10::kConsoleLinearLayout)) {
        return 0;
    }
    gfx10::TextureLayoutDesc desc{};
    desc.dxgi_format = dxgi_format;
    desc.width = width;
    desc.height = height;
    desc.depth = depth;
    desc.array_size = array_size;
    desc.mip_levels = std::max<uint32_t>(1u, mip_levels);
    desc.d3d12_layout = d3d12_layout;
    return gfx10::surface_bytes(desc);
}

// #663: whether read_guest_best_effort(cpu_va, ...) can read anything: false exactly when it would
// fail (a range whose first byte is unreadable fails the whole read and the probe alike). Callers ask
// first, so a range nothing of which is mapped (re-visited at every flush) does not size and zero-fill
// a scratch buffer, up to MiBs, only to drop it.
bool guest_byte_readable(uint64_t cpu_va) {
    uint8_t probe = 0;
    return cpu_va != 0 && com::read_guest(cpu_va, &probe, 1);
}

bool read_guest_best_effort(uint64_t cpu_va, uint8_t* dst, size_t size) {
    if (size == 0) {
        return false;
    }
    if (com::read_guest(cpu_va, dst, size)) {
        return true;
    }
    uint8_t probe = 0;
    if (!com::read_guest(cpu_va, &probe, 1)) {
        return false;
    }
    std::memset(dst, 0, size);
    size_t off = 0;
    while (off < size) {
        const uint64_t cur = cpu_va + off;
        const size_t to_page_end = static_cast<size_t>(kShadowPage - (cur & (kShadowPage - 1)));
        const size_t step = std::min(size - off, to_page_end);
        if (!com::read_guest(cur, dst + off, step)) {
            if (off == 0) {
                dst[0] = probe;
            }
            break;
        }
        off += step;
    }
    return true;
}

}  // namespace

// O36 / #2419: whether two byte ranges are equal (Wasm SIMD128 / SSE2 fast paths in upload_diff_helpers.cpp).
bool same_bytes(const uint8_t* a, const uint8_t* b, size_t n) {
    return upload_diff::same_bytes_simd(a, b, n);
}

namespace {

// R40: helper threads for the shadow comparison. Buffers without write tracking are compared whole
// at every submission: a memory-bandwidth-bound memcmp on the submitting (guest render) thread
// (before shared page views were tracked, os::take_written_pages, ~72% of its time in the menu
// flow: XMem physical pages are file views, which cannot carry MEM_WRITE_WATCH). Split
// across the caller and three helpers it runs ~1.7x faster in the boot (3.7 -> 6.1 GB/s; ~2x on
// an idle machine). run() hands out parts to the helpers and the caller alike and returns when all
// are done; concurrent callers take turns.
#if !defined(__EMSCRIPTEN__)
class ComparePool {
public:
    static ComparePool& get() {
        static ComparePool* pool = new ComparePool();  // never destroyed: helpers run until exit
        return *pool;
    }

    unsigned helpers() const { return static_cast<unsigned>(threads_.size()); }

    void run(unsigned parts, const std::function<void(unsigned)>& fn) {
        std::lock_guard<std::mutex> turn(run_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            fn_ = &fn;
            parts_ = parts;
            next_.store(0, std::memory_order_relaxed);
            done_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
        drain(fn, parts);
        // What is left is at most one part per helper (tens of microseconds): spin rather than pay
        // a blocking wait's wake-up latency once per buffer.
        auto finished = [&] {
            return done_.load(std::memory_order_acquire) == parts && active_.load(std::memory_order_acquire) == 0;
        };
        spin_until(finished);
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, finished);  // (under the lock: no helper can join after this)
        fn_ = nullptr;                   // a helper waking late finds no work
    }

private:
    ComparePool() {
        const unsigned cores = std::thread::hardware_concurrency();
        const unsigned helpers = std::min(1u, cores / 4);  // keep helper thread count within browser-parity guardrail
        for (unsigned i = 0; i < helpers; ++i) {
            threads_.emplace_back([this] { helper(); });
        }
        for (std::thread& t : threads_) {
            t.detach();
        }
    }

    void drain(const std::function<void(unsigned)>& fn, unsigned parts) {
        for (;;) {
            const unsigned k = next_.fetch_add(1, std::memory_order_relaxed);
            if (k >= parts) {
                return;
            }
            fn(k);
            if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == parts) {
                std::lock_guard<std::mutex> lock(mutex_);
                finished_.notify_all();
            }
        }
    }

    // Spins (yielding) for up to ~200 us until `ready()`.
    template <typename Ready>
    static void spin_until(const Ready& ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
        while (!ready()) {
            if (std::chrono::steady_clock::now() > deadline) {
                return;
            }
            std::this_thread::yield();
        }
    }

    void helper() {
        // Native-only `#if !defined(__EMSCRIPTEN__)` helper: does not exist in Chrome Wasm64
        // (just like Dawn's WorkerTaskPool and live_pump), so do NOT count it against the
        // Chrome Wasm64 64-thread parity ceiling (`ScopedRuntimeWasmThread`; #2419, #663).
        playgta6::os::name_this_thread(L"pg6-compare-pool");
        uint64_t seen = 0;
        for (;;) {
            // A flush compares its buffers back to back: wait for the next one spinning first.
            spin_until([&] { return generation_.load(std::memory_order_acquire) != seen; });
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return generation_.load(std::memory_order_relaxed) != seen; });
            seen = generation_.load(std::memory_order_relaxed);
            if (fn_ == nullptr) {
                continue;
            }
            const std::function<void(unsigned)>* fn = fn_;
            const unsigned parts = parts_;
            active_.fetch_add(1, std::memory_order_relaxed);  // (under mutex_, while fn_ is set)
            lock.unlock();
            drain(*fn, parts);
            if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> relock(mutex_);
                finished_.notify_all();
            }
        }
    }

    std::mutex run_mutex_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable finished_;
    const std::function<void(unsigned)>* fn_ = nullptr;  // guarded by mutex_
    unsigned parts_ = 0;                                 // guarded by mutex_
    std::atomic<uint64_t> generation_{0};                // changed under mutex_
    std::atomic<unsigned> active_{0};                    // helpers inside drain(); joins under mutex_
    std::atomic<unsigned> next_{0};
    std::atomic<unsigned> done_{0};
    std::vector<std::thread> threads_;
};
#endif

}  // namespace

void compare_pages(size_t pages,
                   uint64_t bytes,
                   const std::function<bool(size_t)>& same,
                   std::vector<uint8_t>* changed) {
    changed->assign(pages, 0);
    auto compare = [&](size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) {
            (*changed)[i] = same(i) ? 0 : 1;
        }
    };
#if !defined(__EMSCRIPTEN__)
    constexpr uint64_t kPartBytes = 256u << 10;
    constexpr uint64_t kParallelMinBytes = 1u << 20;
    ComparePool& pool = ComparePool::get();
    if (pool.helpers() != 0 && pages != 0 && bytes >= kParallelMinBytes) {
        const uint64_t page_size = std::max<uint64_t>(1, bytes / pages);
        const size_t per_part = static_cast<size_t>(std::max<uint64_t>(1, kPartBytes / page_size));
        const unsigned parts = static_cast<unsigned>((pages + per_part - 1) / per_part);
        pool.run(parts, [&](unsigned k) {
            const size_t first = static_cast<size_t>(k) * per_part;
            compare(first, std::min(pages, first + per_part));
        });
        return;
    }
#endif
    compare(0, pages);
}

uint64_t shader_identity(const void* data, size_t size) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= p[i];
        h *= 0x00000100000001b3ull;
    }
    return h;
}

namespace {

inline uint64_t rotl64(uint64_t v, int r) {
    return (v << r) | (v >> (64 - r));
}

constexpr uint64_t kContentPrime1 = 0x9E3779B185EBCA87ull;
constexpr uint64_t kContentPrime2 = 0xC2B2AE3D27D4EB4Full;

inline uint64_t content_round(uint64_t acc, uint64_t word) {
    return rotl64(acc + word * kContentPrime2, 31) * kContentPrime1;
}

}  // namespace

uint64_t content_hash(const void* data, size_t size) {
    return upload_diff::content_hash_simd(data, size);
}

bool all_zero_bytes(const void* data, size_t size) {
    return upload_diff::all_zero_bytes_simd(data, size);
}

uint64_t hash_dirty_bands(const uint8_t* data, uint32_t total_units, uint32_t band_units,
                          size_t unit_stride, size_t unit_bytes, std::vector<uint64_t>* out_bands) {
    if (out_bands != nullptr) {
        out_bands->clear();
    }
    if (data == nullptr || total_units == 0u || band_units == 0u || unit_bytes == 0u || unit_bytes > unit_stride) {
        return 0u;
    }
    const size_t num_bands = (size_t{total_units} + band_units - 1u) / band_units;
    std::vector<uint64_t> local_bands;
    std::vector<uint64_t>& bands = out_bands != nullptr ? *out_bands : local_bands;
    bands.reserve(num_bands);
    for (uint32_t u = 0; u < total_units; u += band_units) {
        const uint32_t n = std::min(band_units, total_units - u);
        if (unit_bytes == unit_stride) {
            bands.push_back(content_hash(data + size_t{u} * unit_stride, size_t{n} * unit_stride));
        } else {
            uint64_t bh = kContentPrime1 + n;
            for (uint32_t k = 0; k < n; ++k) {
                const uint64_t rh = content_hash(data + size_t{u + k} * unit_stride, unit_bytes);
                bh = content_round(bh, rh);
            }
            bands.push_back(bh);
        }
    }
    return content_hash(bands.data(), bands.size() * sizeof(uint64_t));
}

uint32_t compute_dirty_band_runs(const std::vector<uint64_t>& prev_bands,
                                 const std::vector<uint64_t>& cur_bands,
                                 uint32_t total_units,
                                 uint32_t band_units,
                                 const std::vector<uint8_t>* zero_mask,
                                 std::vector<DirtyBandRun>* out_runs) {
    if (out_runs != nullptr) {
        out_runs->clear();
    }
    if (cur_bands.empty() || total_units == 0u || band_units == 0u) {
        return 0u;
    }
    const bool has_prev = prev_bands.size() == cur_bands.size();
    const bool has_zero = !has_prev && zero_mask != nullptr && zero_mask->size() == cur_bands.size();
    uint32_t changed = 0u;
    for (uint32_t b = 0; b < cur_bands.size(); ++b) {
        if (has_prev) {
            if (prev_bands[b] == cur_bands[b]) {
                continue;
            }
        } else if (has_zero && (*zero_mask)[b] != 0u) {
            continue;
        }
        ++changed;
        if (out_runs == nullptr) {
            continue;
        }
        const uint32_t first = b * band_units;
        const uint32_t count = std::min(band_units, total_units - first);
        if (!out_runs->empty() && out_runs->back().first + out_runs->back().count == first) {
            out_runs->back().count += count;
        } else {
            out_runs->push_back(DirtyBandRun{first, count});
        }
    }
    return changed;
}

uint64_t native_stage_identity(const void* code, size_t code_size, const void* metadata, size_t metadata_size) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& [data, size] : {std::pair<const void*, size_t>{code, code_size}, {metadata, metadata_size}}) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i) {
            h ^= p[i];
            h *= 0x00000100000001b3ull;
        }
    }
    return h;
}

// ---------------------------------------------------------------------------------------------
// Device: shaders, VA ranges, tracked buffers, diagnostics
// ---------------------------------------------------------------------------------------------

bool Device::shader_known(uint64_t identity) const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return known_shaders_.count(identity) != 0;
}

void Device::register_shader_module(uint64_t identity, uint32_t module_id) {
    bridge_->register_shader_module(identity, module_id);
    std::lock_guard<std::mutex> lock(shader_mutex_);
    known_shaders_.insert(identity);
    unresolved_shaders_.erase(std::remove(unresolved_shaders_.begin(), unresolved_shaders_.end(), identity),
                              unresolved_shaders_.end());
}

void Device::note_unresolved_shader(uint64_t identity, ShaderStage stage) {
    static constexpr const char* kStageNames[] = {"vertex", "pixel", "compute"};
    const size_t index = static_cast<size_t>(stage);
    std::lock_guard<std::mutex> lock(shader_mutex_);
    if (std::find(unresolved_shaders_.begin(), unresolved_shaders_.end(), identity) == unresolved_shaders_.end()) {
        unresolved_shaders_.push_back(identity);
        ++unresolved_by_stage_[index];
        char name[24];
        std::snprintf(name, sizeof(name), "0x%016" PRIx64, identity);
        auto facts = shader_sizes_.find(identity);
        const int kind = facts != shader_sizes_.end() ? facts->second.kind : -1;
        os::log(std::string("d3d12_xs: no shader module for DXIL identity ") + name + " (" + kStageNames[index] +
                " shader, DXIL kind " + std::to_string(kind) + "; " +
                (stage == ShaderStage::Compute ? "dispatches" : "draws") + " with it are skipped)");
    }
}

std::array<uint32_t, 3> Device::unresolved_shader_stages() const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return unresolved_by_stage_;
}

void Device::note_native_stages(uint64_t vertex_identity, uint64_t pixel_identity) {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    const bool first = native_stages_[0].empty();
    if (vertex_identity != 0) {
        native_stages_[0].insert(vertex_identity);
    }
    if (pixel_identity != 0) {
        native_stages_[1].insert(pixel_identity);
    }
    if (first) {
        os::log("d3d12_xs: console-native graphics pipelines (Xbox slot 57): stage code is GPU machine code, "
                "not DXIL; their draws are skipped (distinct stages are counted, not listed)");
    }
}

std::array<uint32_t, 2> Device::native_stage_counts() const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return {static_cast<uint32_t>(native_stages_[0].size()), static_cast<uint32_t>(native_stages_[1].size())};
}

std::array<uint32_t, 3> Device::root_signature_versions() const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return root_signature_versions_;
}

void Device::note_shader_size(uint64_t identity, uint64_t bytes, int kind) {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    shader_sizes_[identity] = ShaderFacts{bytes, kind};
}

uint64_t Device::shader_size(uint64_t identity) const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    auto it = shader_sizes_.find(identity);
    return it != shader_sizes_.end() ? it->second.bytes : 0;
}

int Device::shader_kind(uint64_t identity) const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    auto it = shader_sizes_.find(identity);
    return it != shader_sizes_.end() ? it->second.kind : -1;
}

bool Device::claim_skipped_draw_report(const void* pipeline_state) {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return described_pipelines_.insert(pipeline_state).second;
}

void Device::add_skipped_draw_report(const std::string& text) {
    os::log(text);
    std::lock_guard<std::mutex> lock(shader_mutex_);
    if (skipped_draw_reports_.size() < 64) {
        skipped_draw_reports_.push_back(text);
    }
}

std::vector<std::string> Device::skipped_draw_reports() const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return skipped_draw_reports_;
}

std::vector<uint64_t> Device::unresolved_shaders() const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return unresolved_shaders_;
}

uint64_t Device::allocate_gpu_va(uint64_t size) {
    std::lock_guard<std::mutex> lock(va_mutex_);
    const uint64_t va = next_fake_va_;
    next_fake_va_ += align_up(std::max<uint64_t>(size, 1), 64u << 10);
    return va;
}

void Device::track_cpu_buffer(Resource* resource) {
    std::lock_guard<std::mutex> lock(tracked_mutex_);
    tracked_.push_back(resource);
    tracked_unprimed_.insert(resource);
    tracked_slot_tracker_.note_new(resource);
}

void Device::untrack_cpu_buffer(Resource* resource) {
    std::lock_guard<std::mutex> lock(tracked_mutex_);
    tracked_.erase(std::remove(tracked_.begin(), tracked_.end(), resource), tracked_.end());
    tracked_unprimed_.erase(resource);
    tracked_slot_tracker_.erase(resource);
    resource->set_slot_indexed(false);
    buffer_page_index_.remove(resource);
    crosscheck_buffers_.erase(resource);
    resource->flush_indexed = false;
    resource->flush_primed = false;
}

namespace {

const void* texture_slot_key(uint32_t resource_id) {
    return reinterpret_cast<const void*>(static_cast<uintptr_t>(resource_id));
}

}  // namespace

void Device::track_guest_texture(const TrackedTexture& tex) {
    if (tex.resource_id == 0 || tex.gpu_va == 0) {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
    texture_slot_index_.remove(texture_slot_key(tex.resource_id));
    texture_watch_index_.remove(texture_slot_key(tex.resource_id));
    TrackedTexture& slot = tracked_textures_[tex.resource_id];
    const TrackedTexture prev = slot;
    slot = tex;
    slot.inflight_writers = prev.inflight_writers;  // still counted down by their submissions
    slot.recreate_submission = prev.recreate_submission;
    if (prev.resource_id != 0 && prev.host_floor != 0 && prev.width == tex.width && prev.height == tex.height &&
        prev.mip_levels == tex.mip_levels && prev.dxgi_format == tex.dxgi_format && prev.has_create) {
        // Tracked again after a cap shrink: the host texture is still the shrunk one.
        slot.has_create = true;
        slot.create = prev.create;
        slot.host_floor = prev.host_floor;
        slot.host_saved_bytes = prev.host_saved_bytes;
    }
    tracked_texture_index_.insert_tracked(tex.resource_id);
    bump_texture_sync_generation();
}

void Device::set_tracked_texture_row_pitch(uint32_t resource_id, uint32_t row_pitch) {
    if (resource_id == 0u || row_pitch == 0u) return;
    {
        std::shared_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        const auto it = tracked_textures_.find(resource_id);
        if (it == tracked_textures_.end() || it->second.explicit_row_pitch == row_pitch) return;
    }
    std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
    const auto it = tracked_textures_.find(resource_id);
    if (it == tracked_textures_.end() || it->second.explicit_row_pitch == row_pitch) return;
    TrackedTexture& cur = it->second;
    cur.explicit_row_pitch = row_pitch;
    cur.last_upload_hash = 0; cur.subresource_hashes.clear(); cur.subresource_bands.clear();
    cur.slot_hashes.clear(); cur.window_checked = false; cur.dirty_slots.mark_all();
    cur.streaming_full_frames = 0; cur.view_checked = false;
    bump_texture_sync_generation();
}

void Device::untrack_guest_texture(uint32_t resource_id, uint64_t destroy_budget_bytes) {
    uint64_t saved_bytes = 0;
    {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        texture_slot_index_.remove(texture_slot_key(resource_id));
        texture_watch_index_.remove(texture_slot_key(resource_id));
        if (const auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
            // A shrunk host texture is counted at its capped size; its owner note_destroyed()s the full size.
            saved_bytes = it->second.host_saved_bytes;
            tracked_textures_.erase(it);
        }
        copy_destinations_.erase(resource_id);
        readback_owned_.erase(resource_id);
        tracked_texture_index_.erase_all(resource_id);
        bump_texture_sync_generation();
    }
    if (saved_bytes != 0) {
        texture_budget().note_shrunk_released(saved_bytes);
    }
    // Call note_destroyed() BEFORE unregister_texture() so pending textures drop used_ before
    // pending_ and host_used() (used_ - pending_) never momentarily spikes.
    if (destroy_budget_bytes != 0) {
        texture_budget().note_destroyed(destroy_budget_bytes);
    }
    texture_budget().unregister_texture(resource_id);
}

void Device::note_texture_readback_pending(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
    readback_owned_.try_emplace(resource_id);
    tracked_texture_index_.insert_readback_owned(resource_id);
    bump_texture_sync_generation();
}

bool Device::note_texture_readback_retiled(uint32_t resource_id, uint64_t cpu_va, size_t bytes) {
    const void* host = com::guest_to_host(cpu_va, bytes);
    if (resource_id == 0 || host == nullptr) {
        return true;
    }
    // The take goes first (it also consumes the re-tile's own writes), so a guest write racing the
    // hash is reported by the next bind's take.
    os::WriteCursor cursor{};
    cursor.peek_watch = true;
    thread_local std::vector<uint64_t> pages;
    pages.clear();
    const bool primed = os::take_written_pages(host, bytes, &cursor, &pages);
    const uint64_t hash = content_hash(host, bytes);
    std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
    ReadbackOwned& o = readback_owned_[resource_id];
    const bool changed = !o.valid || o.hash != hash || o.va != cpu_va || o.bytes != bytes;
    o.valid = true;
    o.va = cpu_va;
    o.bytes = bytes;
    o.hash = hash;
    o.cursor = cursor;
    o.cursor_primed = primed;
    tracked_texture_index_.insert_readback_owned(resource_id);
    bump_texture_sync_generation();
    return changed;
}

void Device::note_texture_copy_destination(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        texture_slot_index_.remove(texture_slot_key(resource_id));
        copy_destinations_.insert(resource_id);
        if (const auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
            it->second.evictable_placed = false;
        }
        tracked_texture_index_.insert_copy_dest(resource_id);
        bump_texture_sync_generation();
    }
    // GPU-copied / WriteToSubresource textures may hold pixels not mirrored in guest VA memory:
    // pin them and clear evictable in texture_budget() so lossless LRU eviction never drops them.
    texture_budget().set_texture_pinned(resource_id, true);
    texture_budget().set_texture_evictable(resource_id, false);
}

bool Device::tracked_texture_info(uint32_t resource_id, TrackedTexture* out) const {
    if (!tracked_texture_index_.maybe_any(resource_id)) return false;
    std::shared_lock<std::shared_mutex> lock(tracked_textures_mutex_);
    if (!tracked_texture_index_.maybe_tracked_locked(resource_id)) return false;
    const auto it = tracked_textures_.find(resource_id);
    if (it == tracked_textures_.end()) return false;
    if (out != nullptr) *out = it->second;
    return true;
}

void Device::set_detile_fn(DetileFn fn) {
    std::lock_guard<std::mutex> lock(detile_mutex_);
    detile_texture_ = std::move(fn);
    using_default_detile_ = false;
}

namespace {
std::atomic<uint64_t> g_submissions{0};
thread_local uint64_t t_submission = 0;  // 0 = outside ExecuteCommandLists
// Host-reallocatable textures this thread's submission holds packets for (TrackedTexture::inflight_writers).
thread_local std::vector<uint32_t> t_inflight_textures;
}  // namespace

void Device::begin_submission() {
    t_submission = g_submissions.fetch_add(1, std::memory_order_relaxed) + 1;
}

void Device::end_submission() {
    if (!t_inflight_textures.empty()) {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        for (const uint32_t id : t_inflight_textures) {
            if (const auto it = tracked_textures_.find(id); it != tracked_textures_.end()) {
                TrackedTexture& cur = it->second;
                cur.inflight_writers -= std::min(cur.inflight_writers, 1u);
                if (cur.recreate_submission == t_submission) {
                    cur.recreate_submission = 0;
                }
            }
        }
        t_inflight_textures.clear();
    }
    t_submission = 0;
}

bool Device::sync_bound_texture_memory(uint32_t resource_id, CommandEncoder& encoder) {
    if (resource_id == 0) {
        return false;
    }
    // Keep actively bound textures at the MRU front of the VRAM budget LRU table even when
    // their contents are unchanged or skipped by write-mark tracking.
    texture_budget().touch_texture(resource_id, present_epoch());
    TrackedTexture tt{};
    // Fast path for the common case, a bound texture whose last full check is still current: its watched
    // host range and cursor are kept in the entry, so a repeat bind only asks the write tracking whether a
    // page was written since (no copy of the entry, no format / layout / host-range work). Taken with a
    // copy of the cursor, which is kept only when nothing was written; otherwise the full path below runs
    // from the old position and sees the same pages.
    const uint8_t* fast_host = nullptr;
    uint64_t fast_size = 0;
    os::WriteCursor fast_cursor{};
    {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        if (tracked_texture_index_.maybe_readback_owned_locked(resource_id)) {
            const auto ro = readback_owned_.find(resource_id);
            if (ro != readback_owned_.end()) {
                const ReadbackOwned owned = ro->second;
                lock.unlock();
                if (!owned.valid) {
                    return false;  // the first read-back is still in flight
                }
                count_work(Work::TextureSyncOwnedChecks);
                const void* host = com::guest_to_host(owned.va, owned.bytes);
                if (host != nullptr) {
                    // No page written since the last take before a matching hash: still the same bytes, no
                    // hash. Otherwise hash; on a match the cursor of this take (made before the hash) is kept.
                    os::WriteCursor cursor = owned.cursor;
                    cursor.peek_watch = true;
                    thread_local std::vector<uint64_t> owned_pages;
                    owned_pages.clear();
                    const bool tracked = os::take_written_pages(host, owned.bytes, &cursor, &owned_pages);
                    const bool unwritten = tracked && owned.cursor_primed && owned_pages.empty();
                    if (unwritten || content_hash(host, owned.bytes) == owned.hash) {
                        if (unwritten) {
                            count_work(Work::TextureSyncOwnedHashSkips);
                        }
                        lock.lock();
                        const auto ro2 = readback_owned_.find(resource_id);
                        // Only onto the same re-tile's entry (an older cursor would only report more).
                        if (ro2 != readback_owned_.end() && ro2->second.valid && ro2->second.hash == owned.hash &&
                            ro2->second.va == owned.va && ro2->second.bytes == owned.bytes) {
                            ro2->second.cursor = cursor;
                            ro2->second.cursor_primed = tracked;
                        }
                        return false;  // still the bytes our own re-tile wrote: the GPU copy is current
                    }
                }
                // A genuine guest write since the re-tile: the guest owns the texels again.
                lock.lock();
                readback_owned_.erase(resource_id);
                tracked_texture_index_.erase_readback_owned(resource_id);
                if (const auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
                    it->second.dirty_slots.mark_all();
                    it->second.slot_hashes.clear();
                    it->second.window_checked = false;
                    it->second.view_checked = false;
                    it->second.last_upload_hash = 0;
                    bump_texture_sync_generation();
                }
            }
        }
        if (tracked_texture_index_.maybe_copy_dest_locked(resource_id) && copy_destinations_.count(resource_id) != 0) {
            return false;  // a recorded copy defines the texels (note_texture_copy_destination)
        }
        const auto it = tracked_textures_.find(resource_id);
        if (it != tracked_textures_.end()) {
            if (t_submission != 0 && it->second.synced_submission == t_submission) {
                return false;  // already synced into an earlier part of this submission
            }
            it->second.synced_submission = t_submission;
            const TrackedTexture& cur = it->second;
            const uint32_t cap_now = texture_budget().current_cap();
            const uint64_t gpu_map_gen_now =
                os::xmem_windows::gpu_mapping_generation() ^
                (os::xmem_windows::physical_page_write_generation() * 0x9e3779b97f4a7c15ull);
            const bool unsettled =
                cur.has_create && cur.layout >= gfx10::kConsoleLinearLayout &&
                cap_floor_for(cur.width, cur.height, std::max(cur.mip_levels, 1u), cap_now) != cur.host_floor;
            if (!cur.host_evicted && cur.view_checked && cur.view_size != 0 &&
                cur.view_checked_cap == cap_now && cur.view_gpu_map_gen == gpu_map_gen_now && !unsettled &&
                !va_watch::active()) {
                if (cur.view_host == nullptr) {
                    count_work(Work::TextureSyncViewTracked);
                    count_work(Work::TextureSyncViewSkips);
                    return false;
                }
                fast_host = cur.view_host;
                fast_size = cur.view_size;
                fast_cursor = cur.view_cursor;
            } else {
                tt = it->second;
            }
        } else {
            bridge::TextureInfo info{};
            if (!bridge_->texture_info(resource_id, &info) || info.swapchain || info.gpu_va == 0 ||
                info.gpu_va >= kFakeGpuVaBase || info.sample_count > 1) {
                return false;
            }
            tt.resource_id = resource_id;
            tt.gpu_va = info.gpu_va;
            tt.dxgi_format = static_cast<uint32_t>(info.format);
            tt.width = info.width;
            tt.height = info.height;
            tt.depth = info.depth_or_array_size;
            tt.mip_levels = info.mip_levels;
            tt.layout = info.layout;
            tt.streamable = streamed_residency::address_texture_is_streamable(
                info.layout, info.mip_levels, info.storage || info.render_target || info.depth_stencil);
            tt.dimension = info.dimension == GpuTextureDimension::Dim1D
                               ? ResourceDimension::Texture1D
                               : (info.dimension == GpuTextureDimension::Dim3D ? ResourceDimension::Texture3D
                                                                             : ResourceDimension::Texture2D);
            tt.sample_count = info.sample_count;
            tt.synced_submission = t_submission;
            tracked_textures_[resource_id] = tt;
            tracked_texture_index_.insert_tracked(resource_id);
        }
    }
    if (fast_host != nullptr) {
        thread_local std::vector<uint64_t> fast_pages;
        fast_pages.clear();
        fast_cursor.peek_watch = true;  // as the full path's take
        const bool tracked = os::take_written_pages(fast_host, fast_size, &fast_cursor, &fast_pages);
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        const auto it = tracked_textures_.find(resource_id);
        if (it == tracked_textures_.end()) {
            return false;
        }
        TrackedTexture& cur = it->second;
        // Still the range and check the cursor was copied from (another thread's full check may have
        // cleared it meanwhile: then it is not skipped on this cursor).
        if (tracked && fast_pages.empty() && !cur.host_evicted && cur.view_checked && cur.view_host == fast_host &&
            cur.view_size == fast_size && cur.view_checked_cap == texture_budget().current_cap() &&
            cur.view_gpu_map_gen ==
                (os::xmem_windows::gpu_mapping_generation() ^
                 (os::xmem_windows::physical_page_write_generation() * 0x9e3779b97f4a7c15ull))) {
            cur.view_cursor = fast_cursor;
            count_work(Work::TextureSyncViewTracked);
            count_work(Work::TextureSyncViewSkips);
            return false;
        }
        tt = cur;  // written (or could not tell): the full path, from the entry's own cursor
    }
    if (tt.gpu_va == 0 || tt.width == 0 || tt.height == 0 || tt.sample_count > 1) {
        return false;
    }
    const DxgiFormatLayout l = dxgi_format_layout(tt.dxgi_format);
    if (!l.known || l.block_bytes == 0 || l.block_width == 0 || l.block_height == 0 || l.planes > 1) {
        return false;
    }
    bridge::TextureInfo created{};
    const bool have_info = bridge_->texture_info(resource_id, &created);
    const pso::FormatUsage map_usage =
        have_info && created.depth_stencil  ? pso::FormatUsage::DepthStencil
        : have_info && created.render_target ? pso::FormatUsage::RenderTarget
        : have_info && created.sampled_only  ? pso::FormatUsage::SampledOnly
                                             : pso::FormatUsage::Sampled;
    const pso::TextureFormatMapping mapping =
        pso::map_texture_format(static_cast<pso::DxgiFormat>(tt.dxgi_format), map_usage, bridge_->options().features);
    if (!mapping.supported() || pso::has_depth_aspect(mapping.format) || pso::has_stencil_aspect(mapping.format)) {
        return false;
    }
    const bool format_mismatch =
        have_info && created.created_format != pso::WgpuTextureFormat::Undefined &&
        !bridge::is_compatible_view_format(created.created_format, mapping.format);
    const bool needs_conversion =
        format_mismatch ||
        (mapping.diagnostics & (pso::FormatDiag::NeedsCpuConversion | pso::FormatDiag::FeatureFallback)) != 0;
    // 16-bit normalized texels for a SampledOnly texture: converted to its float representation
    // (pso::convert_norm16_texels; exact as float32, reported once when it is float16).
    uint8_t probe_dst[4] = {};
    const uint8_t probe_src[2] = {};
    const bool convert_norm16 = !format_mismatch && needs_conversion &&
                                pso::convert_norm16_texels(static_cast<pso::DxgiFormat>(tt.dxgi_format),
                                                           mapping.format, probe_src, 1, probe_dst);
    if (convert_norm16 && (mapping.diagnostics & pso::FormatDiag::LossyConversion) != 0) {
        bool first = false;
        {
            std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
            first = lossy_reported_.insert(tt.dxgi_format).second;
        }
        if (first) {
            os::log(std::string("d3d12_xs: DXGI format ") + std::to_string(tt.dxgi_format) +
                    " is sampled as " + pso::texture_format_name(mapping.format) +
                    " (16-bit normalized formats are not filterable in WebGPU and float32-filterable is not "
                    "enabled): uploads round each value to float16 (11-bit mantissa)");
        }
    }
    // Promoted CPU-upload formats (A8_UNORM, B5G5R5A1_UNORM, B4G4R4A4_UNORM -> rgba8unorm;
    // Xbox HDR R10G10B10_7E3_A2_FLOAT / R10G10B10_6E4_A2_FLOAT -> rgba16float).
    const CpuWidenSpec widen_spec =
        (!format_mismatch && needs_conversion)
            ? cpu_widen_spec(static_cast<pso::DxgiFormat>(tt.dxgi_format), mapping.format)
            : CpuWidenSpec{};
    const bool convert_widen = widen_spec.src_bpp != 0;
    if (needs_conversion && !convert_norm16 && !convert_widen) {
        // The GPU texture has a substitute format (e.g. rgba8unorm for BC without the feature):
        // the guest's texels do not fit it and are not converted. Skip, reported once per texture.
        bool first = false;
        {
            std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
            first = conversion_skipped_.insert(resource_id).second;
        }
        if (first) {
            note_unsupported_copy("texture upload: DXGI format " + std::to_string(tt.dxgi_format) +
                                  " has a substitute WebGPU format that needs CPU conversion (not implemented); "
                                  "texels not uploaded");
        }
        return false;
    }
    const uint32_t w = tt.width;
    const uint32_t h = (tt.dimension == ResourceDimension::Texture1D) ? 1u : std::max<uint32_t>(1u, tt.height);
    const uint32_t d = (tt.dimension == ResourceDimension::Texture3D) ? std::max<uint32_t>(1u, tt.depth) : 1u;
    const uint32_t layers = (tt.dimension == ResourceDimension::Texture3D) ? 1u : std::max<uint32_t>(1u, tt.depth);
    const uint32_t mips = std::max<uint32_t>(1u, tt.mip_levels);
    const uint32_t blocks_x = (w + l.block_width - 1u) / l.block_width;
    const uint32_t blocks_y = (h + l.block_height - 1u) / l.block_height;
    const uint64_t tight_row_bytes = uint64_t{blocks_x} * l.block_bytes;
    const uint64_t tight_mip0_bytes = tight_row_bytes * blocks_y * d;
    if (va_watch::active()) [[unlikely]] {  // (the detail string is built on every bind otherwise)
        va_watch::touch("upload (bound texture memory)", tt.gpu_va, tight_mip0_bytes * layers,
                        "texture id " + std::to_string(resource_id) + ", DXGI format " + std::to_string(tt.dxgi_format));
    }
    const uint64_t explicit_pitch =
        (tt.explicit_row_pitch >= tight_row_bytes && mips == 1u && layers == 1u && d == 1u)
            ? uint64_t{tt.explicit_row_pitch} : 0u;
    constexpr uint64_t kMaxSyncTextureBytes = 64u << 20;
    if (tight_mip0_bytes == 0 || align_up(std::max(tight_row_bytes, explicit_pitch), 256u) * blocks_y * d > kMaxSyncTextureBytes) {
        return false;
    }
    // Console layouts (0x100 | swizzle mode, linear 0x100 included) use GFX10 detile unless explicit linear T# pitch is set.
    const bool is_tiled = (explicit_pitch == 0u) && (tt.layout >= gfx10::kConsoleLinearLayout);
    const bool is_tiny = (w <= 2u && h <= 2u);
    DetileFn detile_fn;
    bool using_default_detile = false;
    {
        std::lock_guard<std::mutex> lock(detile_mutex_);
        detile_fn = detile_texture_;
        using_default_detile = using_default_detile_;
    }
    if (is_tiled && !detile_fn && !is_tiny) {
        return false;
    }

    // The subresources this layout places (subresource index = mip + slice * mips). Console
    // layouts: every mip and array slice of the GFX10 surface (gfx10::MipPlacement; linear 0x100
    // follows addrlib's ADDR_SW_LINEAR chain, #678). D3D12 layouts 0-3: mip 0 at the base; array
    // slices only where every candidate rule gives the same slice stride (one mip, rows a
    // multiple of 256 B).
    struct Sub {
        uint32_t mip;
        uint32_t slice;
    };
    std::vector<Sub> subs;
    uint64_t tiled_bytes = 0;
    if (is_tiled && detile_fn) {
        tiled_bytes = tiled_surface_bytes(tt.layout, tt.dxgi_format, w, h, d, mips, layers);
    }
    const bool whole_surface = tiled_bytes != 0;
    const uint32_t linear_layers = (!is_tiled && layers > 1u && mips == 1u && tight_row_bytes % 256u == 0u) ? layers : 1u;
    for (uint32_t s = 0; s < (whole_surface ? layers : linear_layers); ++s) {
        for (uint32_t m = 0; m < (whole_surface ? mips : 1u); ++m) {
            subs.push_back({m, s});
        }
    }

    // Safely access the source bytes via CPU-window translation (never crashes on unmapped/guard pages).
    const uint64_t cpu_va = cpu_address_for_gpu(tt.gpu_va);
    const uint64_t fallback_size = tight_mip0_bytes * linear_layers;
    if (fallback_size == 0 || fallback_size > kMaxSyncTextureBytes) {
        return false;
    }
    uint64_t primary_size = fallback_size;
    if (explicit_pitch != 0u) {
        const uint64_t explicit_bytes = explicit_pitch * blocks_y;
        if (explicit_bytes > 0u && explicit_bytes <= kMaxSyncTextureBytes) primary_size = explicit_bytes;
    } else if (is_tiled && detile_fn) {
        if (tiled_bytes == 0) {
            GuestResourceDesc tmp{};
            tmp.Dimension = tt.dimension;
            tmp.Width = w;
            tmp.Height = h;
            tmp.DepthOrArraySize = static_cast<uint16_t>(
                std::min<uint32_t>(tt.dimension == ResourceDimension::Texture3D ? d : layers, 0xFFFFu));
            tmp.MipLevels = 1;
            tmp.Format = tt.dxgi_format;
            tmp.SampleCount = 1;
            tmp.Layout = tt.layout;
            tiled_bytes = committed_memory_size(tmp);
        }
        const uint64_t tiled_read = std::max<uint64_t>(tiled_bytes, tight_mip0_bytes);
        if (tiled_read > 0 && tiled_read <= kMaxSyncTextureBytes) {
            primary_size = tiled_read;
        }
    }

    // G68 (#663): when the texture lives in the translated CPU window, skip reading, zero-scanning
    // and hashing altogether if none of its 64 KiB slots were marked written since the last check
    // (either via flush_cpu_buffers's shared MarkPass or directly since then).
    // A host-reallocatable texture whose allocation does not match the cap in force is due a pass even
    // when its memory is unchanged (the cap moved, or a restore was held back by the hysteresis).
    const auto host_unsettled = [&](const TrackedTexture& cur) {
        return cur.has_create && cur.layout >= gfx10::kConsoleLinearLayout &&
               cap_floor_for(cur.width, cur.height, std::max(cur.mip_levels, 1u), texture_budget().current_cap()) !=
                   cur.host_floor;
    };
    const bool in_window = os::guest_window::translated(cpu_va);
    const bool verify_marks = in_window && os::guest_window::write_marks_verified();
    bool unmarked = false;
    bool needs_window_checked = false;
    texture_dirty_slots::DirtySlotMask active_dirty;
    texture_dirty_slots::SlotSpan slot_span{};
    if (in_window && primary_size > 0) {
        slot_span = texture_dirty_slots::slot_span_for_window_range(cpu_va, primary_size);
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        const auto it = tracked_textures_.find(resource_id);
        if (it == tracked_textures_.end()) {
            return false;
        }
        TrackedTexture& cur = it->second;
        const bool same_range = cur.window_indexed && cur.window_indexed_va == cpu_va &&
                                cur.window_indexed_size == primary_size;
        if (!same_range) {
            texture_slot_index_.add(texture_slot_key(resource_id), cpu_va, primary_size);
            cur.window_indexed = true;
            cur.window_indexed_va = cpu_va;
            cur.window_indexed_size = primary_size;
            cur.window_checked = false;
            cur.streaming_full_frames = 0;
            cur.dirty_slots.reset_for_range(slot_span.slot_count, /*mark_all_dirty=*/true);
            cur.slot_hashes.clear();
        } else if (cur.dirty_slots.slot_count != slot_span.slot_count) {
            cur.dirty_slots.reset_for_range(slot_span.slot_count, /*mark_all_dirty=*/true);
        }
        active_dirty = cur.dirty_slots;
        if (!active_dirty.is_all_dirty()) {
            texture_dirty_slots::collect_live_window_dirty_slots(cpu_va, primary_size, &active_dirty);
        }
        const bool dirty_now = cur.host_evicted || !same_range || active_dirty.any() || host_unsettled(cur);
        if (!dirty_now && cur.window_checked) {
            unmarked = true;
            if (!verify_marks) {
                cur.streaming_full_frames = 0;
            }
        } else {
            // Clear before reading so a write racing with the scan re-marks the slot for the next sync.
            cur.dirty_slots.clear();
        }
        needs_window_checked = !cur.window_checked;
    }
    if (unmarked && !verify_marks) {
        return false;
    }

    // Native shared page views (no translated window): the same skip, from the per-page write
    // stamps of os::take_written_pages (the OS write bits are fanned out to every cursor; false where the
    // range cannot be tracked, which keeps the full read). A texture whose last full check
    // (zero scan / hash) is still current and whose pages were not written since is unchanged.
    bool view_tracked = false;
    const uint64_t gpu_map_gen_before_read =
        os::xmem_windows::gpu_mapping_generation() ^
        (os::xmem_windows::physical_page_write_generation() * 0x9e3779b97f4a7c15ull);
    if (!in_window && primary_size > 0) {
        if (const auto* host = static_cast<const uint8_t*>(com::guest_to_host(cpu_va, static_cast<size_t>(primary_size)))) {
            os::WriteCursor cursor{};
            bool same_range = false;
            {
                std::shared_lock<std::shared_mutex> lock(tracked_textures_mutex_);
                const auto it = tracked_textures_.find(resource_id);
                if (it == tracked_textures_.end()) {
                    return false;
                }
                same_range = it->second.view_host == host && it->second.view_size == primary_size;
                if (same_range) {
                    cursor = it->second.view_cursor;
                }
            }
            std::vector<uint64_t> pages;
            cursor.peek_watch = true;  // uncollected OS write bits count as written; no reset per texture
            const bool tracked = os::take_written_pages(host, primary_size, &cursor, &pages);
            bool skip = false;
            {
                std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
                const auto it = tracked_textures_.find(resource_id);
                if (it == tracked_textures_.end()) {
                    return false;
                }
                TrackedTexture& cur = it->second;
                // a changed texture-budget cap (#1596) or Slot-31 GPU page remap is never skipped
                const uint32_t cap_now = texture_budget().current_cap();
                skip = tracked && same_range && !cur.host_evicted && cur.view_checked && pages.empty() &&
                       cur.view_checked_cap == cap_now && cur.view_gpu_map_gen == gpu_map_gen_before_read &&
                       !host_unsettled(cur);
                if (!skip) {
                    cur.view_checked = false;  // set again once a full check of this call completes
                }
                if (!same_range || !texture_watch_index_.contains(texture_slot_key(resource_id))) {
                    texture_watch_index_.add(texture_slot_key(resource_id), reinterpret_cast<uintptr_t>(host),
                                             reinterpret_cast<uintptr_t>(host) + static_cast<uintptr_t>(primary_size));
                }
                cur.view_host = host;
                cur.view_size = primary_size;
                cur.view_cursor = cursor;  // also after a refusal: its commit position is current, never stale
            }
            count_work(tracked ? Work::TextureSyncViewTracked : Work::TextureSyncUntracked);
            if (skip) {
                count_work(Work::TextureSyncViewSkips);
                return false;
            }
            view_tracked = tracked;
        }
    }
    auto note_view_checked = [&]() {
        if (!view_tracked) {
            return;
        }
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        if (auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
            it->second.view_checked = true;
            it->second.view_checked_cap = texture_budget().current_cap();
            it->second.view_gpu_map_gen = gpu_map_gen_before_read;
        }
    };

    texture_slot_hashes::SlotHashTable new_slot_hashes;
    auto note_window_checked = [&]() {
        note_view_checked();
        if (!needs_window_checked && new_slot_hashes.empty()) return;
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        if (auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
            if (it->second.window_indexed && it->second.window_indexed_va == cpu_va &&
                it->second.window_indexed_size == primary_size) {
                if (needs_window_checked) it->second.window_checked = true;
                if (!new_slot_hashes.empty() && !it->second.host_evicted) it->second.slot_hashes = std::move(new_slot_hashes);
            }
        }
    };

    // G68 / R14 Fixes 1, 3, 5 + R13 Task 4 (#663, #2419):
    //  - Inspect contiguous guest memory in place under a short arena ReadHold (`view`), or inspect
    //    split-window ranges segment-by-segment in place before allocating or copying scratch.
    //  - For single-subresource 2D linear / console-linear surfaces, compute dirty band runs and emit
    //    WriteTexture packets directly from guest memory (0 SyncScratch copies!).
    //  - Back SyncScratch / PadScratch with the bounded device-wide pool (max 4 buffers / 24 MiB,
    //    auto-releasing > 2 MiB buffers on return).
    texture_sync_scratch::Lease sync_scratch(&texture_sync_scratch_pool_);
    texture_sync_scratch::Lease pad_scratch(&texture_sync_scratch_pool_);
    std::optional<com::GuestRangeView> view;  // arena lock held while src_data points into guest memory
    const uint8_t* src_data = nullptr;
    size_t src_size = 0;
    bool split_window_in_place = false;
    auto try_map_or_read_native = [&](uint64_t size) -> bool {
        if (size == 0) {
            return false;
        }
        if (os::xmem_windows::has_gpu_page_mappings_in_range(tt.gpu_va, size)) {
            streamed_residency::PartialReadResult partial{};
            if (streamed_residency::read_gpu_window_memory_best_effort(
                    tt.gpu_va, cpu_va, static_cast<size_t>(size), [&](size_t n) { return sync_scratch.ensure(n); },
                    &src_data, &src_size, &partial)) {
                texture_budget().note_sync_copy(size);
                view_tracked = true;
                std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
                if (auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
                    it->second.view_host = nullptr;
                    it->second.view_size = size;
                }
                return true;
            }
            sync_scratch.reset_size();
            return false;
        }
        view.emplace(cpu_va, static_cast<size_t>(size));
        if (const uint8_t* live = view->data()) {
            src_data = live;
            src_size = static_cast<size_t>(size);
            return true;
        }
        view.reset();
        if (in_window) {
            if (!streamed_residency::has_any_readable_guest_page(cpu_va, static_cast<size_t>(size))) {
                return false;
            }
            split_window_in_place = true;
            src_size = static_cast<size_t>(size);
            return true;
        }
        streamed_residency::PartialReadResult partial{};
        if (streamed_residency::read_texture_memory_best_effort(
                cpu_va, static_cast<size_t>(size), [&](size_t n) { return sync_scratch.ensure(n); }, &src_data,
                &src_size, &partial)) {
            texture_budget().note_sync_copy(size);
            return true;
        }
        sync_scratch.reset_size();
        return false;
    };
    bool read_ok = try_map_or_read_native(primary_size);
    if (!read_ok && fallback_size != primary_size) {
        read_ok = try_map_or_read_native(fallback_size);
    }
    if (!read_ok) {
        return false;
    }

    const uint64_t aligned_row_pitch = align_up(tight_row_bytes, 256u);
    const uint64_t console_linear_pitch =
        (explicit_pitch != 0u && (explicit_pitch % 256u) == 0u && explicit_pitch >= aligned_row_pitch)
            ? explicit_pitch : aligned_row_pitch;
    const uint64_t console_linear_bytes = console_linear_pitch * blocks_y;
    const bool tight_fallback =
        tt.layout == gfx10::kConsoleLinearLayout && mips == 1u && layers == 1u && d == 1u &&
        src_size == tight_mip0_bytes && tight_mip0_bytes < console_linear_bytes;
    const bool single_linear_direct =
        subs.size() == 1u && (!is_tiled || tight_fallback) && !convert_norm16 && !convert_widen &&
        ((explicit_pitch == 0u && src_size == tight_mip0_bytes) ||
         (explicit_pitch == tight_row_bytes && src_size >= tight_mip0_bytes));
    const bool single_console_linear_direct =
        !single_linear_direct && subs.size() == 1u && mips == 1u && layers == 1u && d == 1u &&
        !convert_norm16 && !convert_widen && src_size >= console_linear_bytes &&
        ((explicit_pitch != 0u && explicit_pitch == console_linear_pitch) ||
         (explicit_pitch == 0u && using_default_detile && tt.layout == gfx10::kConsoleLinearLayout &&
          whole_surface && tiled_bytes == console_linear_bytes));
    const bool single_strided_explicit_direct =
        !single_linear_direct && !single_console_linear_direct && subs.size() == 1u && mips == 1u &&
        layers == 1u && d == 1u && !convert_norm16 && !convert_widen &&
        explicit_pitch > tight_row_bytes && (explicit_pitch % 256u) != 0u &&
        src_size >= explicit_pitch * blocks_y;
    const bool direct_2d_linear =
        (single_linear_direct || single_console_linear_direct || single_strided_explicit_direct) && d == 1u;
    // G75 (#663, #2419): guard streaming hash-skip with dirty_slots.fraction_dirty() >= 0.75f.
    const bool streaming_eligible = in_window && !verify_marks && direct_2d_linear && blocks_y > kUploadBandRows;
    const bool skip_streaming_hash =
        streaming_eligible && tt.ever_uploaded && tt.streaming_full_frames >= 3u &&
        active_dirty.fraction_dirty() >= 0.75f;
    const bool streaming_race_active =
        !tt.ever_uploaded || tt.streaming_full_frames > 0u || active_dirty.fraction_dirty() >= 0.75f;
    const bool streaming_async_race_guard = direct_2d_linear && blocks_y > kUploadBandRows && !verify_marks &&
        (in_window ? (streaming_race_active && active_dirty.fraction_dirty() >= 0.25f) : (view && view->held()));
    const uint64_t direct_row_stride = single_console_linear_direct
        ? console_linear_pitch
        : (single_strided_explicit_direct ? explicit_pitch : tight_row_bytes);
    const uint64_t direct_surface_bytes = direct_row_stride * blocks_y;
    const uint32_t direct_num_bands = (blocks_y + kUploadBandRows - 1u) / kUploadBandRows;
    const bool can_partial_bands =
        in_window && !verify_marks && !skip_streaming_hash && !streaming_async_race_guard && direct_2d_linear &&
        blocks_y > kUploadBandRows && tt.ever_uploaded && !tt.host_evicted && !host_unsettled(tt) &&
        !active_dirty.is_all_dirty() && !tt.subresource_bands.empty() &&
        tt.subresource_bands[0].size() == direct_num_bands;
    texture_dirty_slots::DirtyBandMask dirty_band_mask;
    if (can_partial_bands) {
        texture_dirty_slots::map_dirty_slots_to_bands(active_dirty, cpu_va, direct_row_stride, blocks_y,
                                                      kUploadBandRows, &dirty_band_mask);
    }

    auto clear_host_evicted_if_zero = [&]() {
        if (tt.host_evicted) {
            std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
            if (auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) it->second.host_evicted = false;
        }
        note_window_checked();
    };

    std::vector<uint64_t> direct_bands;
    uint64_t hash = 0;
    uint64_t scanned_bytes = 0;
    bool partial_unchanged = false;
    const size_t inspect_bytes = direct_2d_linear ? static_cast<size_t>(direct_surface_bytes) : src_size;
    if (streaming_async_race_guard && inspect_bytes != 0u) {
        if (split_window_in_place) {
            uint8_t* snap = sync_scratch.ensure(inspect_bytes);
            streamed_residency::PartialReadResult pr{};
            streamed_residency::read_guest_partial_best_effort(cpu_va, snap, inspect_bytes, &pr);
            if (!pr.any_readable) return false;
            src_data = snap;
            src_size = inspect_bytes;
            split_window_in_place = false;
        } else if (view && view->held() && inspect_bytes <= src_size) {
            uint8_t* snap = sync_scratch.ensure(inspect_bytes);
            std::memcpy(snap, src_data, inspect_bytes);
            src_data = snap;
            src_size = inspect_bytes;
            view.reset();
        }
    }
    const bool use_slot_hashes = in_window && !(direct_2d_linear && blocks_y > kUploadBandRows) &&
                                 !skip_streaming_hash && slot_span.valid && inspect_bytes == primary_size;
    if (use_slot_hashes) {
        const bool can_slot_partial = !verify_marks && tt.ever_uploaded && !tt.host_evicted && !host_unsettled(tt) &&
                                      tt.cap_floor_applied == 0u && !active_dirty.is_all_dirty() &&
                                      tt.slot_hashes.matches(cpu_va, inspect_bytes, slot_span);
        const auto sres = texture_slot_hashes::inspect_with_slot_hashes(
            split_window_in_place ? nullptr : src_data, cpu_va, inspect_bytes, slot_span,
            can_slot_partial ? &tt.slot_hashes : nullptr, can_slot_partial ? &active_dirty : nullptr,
            can_slot_partial, !tt.ever_uploaded, &new_slot_hashes);
        if (!sres.any_readable) return false;
        if (!tt.ever_uploaded && sres.all_zero) { clear_host_evicted_if_zero(); return false; }
        scanned_bytes = sres.scanned_bytes;
        partial_unchanged = sres.partial_unchanged;
        hash = sres.surface_hash;
    } else if (split_window_in_place) {
        if (skip_streaming_hash) {
            // Streaming fast path: emit full surface directly without hashing.
        } else if (direct_2d_linear && blocks_y > kUploadBandRows) {
            const auto probe = texture_band_upload::inspect_split_window_linear_bands(
                cpu_va, blocks_y, kUploadBandRows, direct_row_stride,
                can_partial_bands ? &tt.subresource_bands[0] : nullptr,
                can_partial_bands ? &dirty_band_mask : nullptr, !tt.ever_uploaded, &direct_bands);
            if (!probe.any_readable) return false;
            if (!tt.ever_uploaded && probe.all_zero) { clear_host_evicted_if_zero(); return false; }
            scanned_bytes = probe.scanned_bytes;
            if (can_partial_bands && !probe.any_band_changed) partial_unchanged = true;
            else hash = probe.surface_hash;
        } else {
            const auto probe = texture_band_upload::inspect_split_window_surface(cpu_va, inspect_bytes, true);
            if (!probe.any_readable) return false;
            if (!tt.ever_uploaded && probe.all_zero) { clear_host_evicted_if_zero(); return false; }
            scanned_bytes = probe.scanned_bytes;
            hash = probe.hash;
        }
    } else {
        if (!tt.ever_uploaded && all_zero_bytes(src_data, inspect_bytes)) { clear_host_evicted_if_zero(); return false; }
        if (skip_streaming_hash) {
            // Streaming fast path: skip content_hash() and emit full surface directly.
        } else if (direct_2d_linear && blocks_y > kUploadBandRows) {
            const auto bres = texture_band_upload::hash_contiguous_linear_bands(
                src_data, blocks_y, kUploadBandRows, direct_row_stride,
                can_partial_bands ? &tt.subresource_bands[0] : nullptr,
                can_partial_bands ? &dirty_band_mask : nullptr, &direct_bands);
            scanned_bytes = bres.scanned_bytes;
            if (can_partial_bands && !bres.any_band_changed) partial_unchanged = true;
            else hash = bres.surface_hash;
        } else {
            hash = content_hash(src_data, inspect_bytes);
            scanned_bytes = inspect_bytes;
        }
    }

    if (partial_unchanged ||
        (!skip_streaming_hash && !tt.host_evicted && tt.ever_uploaded && tt.last_upload_hash != 0 &&
         hash == tt.last_upload_hash && !host_unsettled(tt))) {
        texture_budget().note_sync_unchanged_split(scanned_bytes, in_window);
        if (streaming_eligible && tt.streaming_full_frames != 0) {
            std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
            if (auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
                it->second.streaming_full_frames = 0;
            }
        }
        note_window_checked();
        return false;
    }
    if (unmarked && verify_marks && !texture_dirty_slots::any_window_slot_marked(cpu_va, primary_size)) {
        os::guest_window::note_verify_miss(cpu_va);
    }

    // R14 Fix 1 (#2419): direct band emission for single-subresource 2D linear / console-linear
    // surfaces (Bink2 Y/U/V/A planes, linear UI atlases). Compute dirty runs and emit WriteTexture
    // straight from guest memory while holding the short arena ReadHold (0 SyncScratch copies!).
    if (direct_2d_linear) {
        std::vector<DirtyBandRun> runs;
        uint32_t held_floor = 0;
        uint32_t host_floor_now = 0;
        bool should_emit = false;
        {
            std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
            const auto it = tracked_textures_.find(resource_id);
            if (it == tracked_textures_.end()) {
                return false;
            }
            TrackedTexture& cur = it->second;
            if (cur.recreate_submission != 0 && t_submission != 0) {
                cur.dirty_slots.mark_all();
                cur.view_checked = false;
                cur.last_upload_hash = 0;
                return false;
            }
            host_floor_now = cur.has_create ? cur.host_floor : 0u;
            if (!skip_streaming_hash && !cur.host_evicted && cur.ever_uploaded && cur.last_upload_hash != 0 &&
                cur.last_upload_hash == hash) {
                if (streaming_eligible) {
                    cur.streaming_full_frames = 0;
                }
                if (view_tracked) {
                    cur.view_checked = true;
                    cur.view_checked_cap = texture_budget().current_cap();
                    cur.view_gpu_map_gen = gpu_map_gen_before_read;
                }
                if (cur.window_indexed && cur.window_indexed_va == cpu_va && cur.window_indexed_size == primary_size) {
                    if (needs_window_checked) cur.window_checked = true;
                    if (!new_slot_hashes.empty()) cur.slot_hashes = std::move(new_slot_hashes);
                }
                return false;
            }
            cur.last_upload_hash = skip_streaming_hash ? 0 : hash;
            cur.ever_uploaded = true;
            cur.host_evicted = false;
            if (view_tracked) {
                cur.view_checked = true;
                cur.view_checked_cap = texture_budget().current_cap();
                cur.view_gpu_map_gen = gpu_map_gen_before_read;
            }
            if (cur.window_indexed && cur.window_indexed_va == cpu_va && cur.window_indexed_size == primary_size) {
                if (needs_window_checked) cur.window_checked = true;
                if (!new_slot_hashes.empty()) cur.slot_hashes = std::move(new_slot_hashes);
            }
            cur.subresource_hashes.resize(size_t{mips} * layers, 0);
            cur.subresource_bands.resize(size_t{mips} * layers);
            uint64_t& seen = cur.subresource_hashes[0];
            std::vector<uint64_t>& prev = cur.subresource_bands[0];
            if (skip_streaming_hash) {
                prev.clear();
                seen = 0;
                runs.push_back(DirtyBandRun{0u, blocks_y});
                should_emit = true;
            } else if (seen == hash) {
                if (streaming_eligible) {
                    cur.streaming_full_frames = 0;
                }
            } else {
                if (!direct_bands.empty() && seen != 0 && prev.size() == direct_bands.size()) {
                    const uint32_t changed_bands = compute_dirty_band_runs(
                        prev, direct_bands, blocks_y, kUploadBandRows, /*zero_mask=*/nullptr, &runs);
                    if (streaming_eligible) {
                        if (changed_bands * 4u >= direct_bands.size() * 3u) {
                            cur.streaming_full_frames = static_cast<uint8_t>(
                                std::min<uint32_t>(uint32_t{cur.streaming_full_frames} + 1u, 8u));
                        } else {
                            cur.streaming_full_frames = 0;
                        }
                    }
                }
                if (runs.empty()) {
                    runs.push_back(DirtyBandRun{0u, blocks_y});
                }
                prev = std::move(direct_bands);
                seen = hash;
                should_emit = true;
            }
            if (should_emit && (cur.has_create || cur.evictable_placed) && t_submission != 0) {
                ++cur.inflight_writers;
                t_inflight_textures.push_back(resource_id);
            }
            held_floor = bridge::held_mip_floor(cur.subresource_hashes, mips, layers, cur.streamable);
        }
        if (should_emit && host_floor_now == 0u) {
            uint64_t split_copied_bytes = 0;
            if (single_strided_explicit_direct) {
                const size_t pad_tail = static_cast<size_t>(aligned_row_pitch - tight_row_bytes);
                for (const DirtyBandRun& run : runs) {
                    const size_t dst_bytes = size_t{run.count} * static_cast<size_t>(aligned_row_pitch);
                    const size_t src_bytes = size_t{run.count} * static_cast<size_t>(explicit_pitch);
                    uint8_t* buf = pad_scratch.ensure(std::max(dst_bytes, src_bytes));
                    if (split_window_in_place) {
                        streamed_residency::PartialReadResult pr{};
                        streamed_residency::read_guest_partial_best_effort(cpu_va + uint64_t{run.first} * explicit_pitch, buf, src_bytes, &pr);
                        split_copied_bytes += src_bytes;
                        const auto repack_row = [&](size_t r) {
                            uint8_t* dst = buf + r * static_cast<size_t>(aligned_row_pitch);
                            std::memmove(dst, buf + r * static_cast<size_t>(explicit_pitch), static_cast<size_t>(tight_row_bytes));
                            if (pad_tail != 0) std::memset(dst + tight_row_bytes, 0, pad_tail);
                        };
                        if (aligned_row_pitch >= explicit_pitch) { for (size_t r = run.count; r-- > 0;) repack_row(r); }
                        else { for (size_t r = 0; r < run.count; ++r) repack_row(r); }
                    } else {
                        const uint8_t* base = src_data + size_t{run.first} * static_cast<size_t>(explicit_pitch);
                        for (size_t r = 0; r < run.count; ++r) {
                            uint8_t* dst = buf + r * static_cast<size_t>(aligned_row_pitch);
                            std::memcpy(dst, base + r * static_cast<size_t>(explicit_pitch), static_cast<size_t>(tight_row_bytes));
                            if (pad_tail != 0) std::memset(dst + tight_row_bytes, 0, pad_tail);
                        }
                    }
                    encoder.write_texture(resource_id, 0u, 0u, run.first * l.block_height, 0u, blocks_x * l.block_width,
                                          run.count * l.block_height, 1u, static_cast<uint32_t>(aligned_row_pitch),
                                          run.count, buf, static_cast<uint32_t>(dst_bytes));
                    count_work(Work::TextureUploads); note_upload(dst_bytes); note_texture_upload();
                }
            } else {
                texture_band_upload::LinearEmitDesc emit_desc{
                    resource_id, 0u, 0u, blocks_x * l.block_width, blocks_y * l.block_height, 1u, blocks_y,
                    l.block_height, static_cast<uint32_t>(single_console_linear_direct ? console_linear_pitch : aligned_row_pitch),
                    static_cast<uint32_t>(tight_row_bytes), !single_console_linear_direct && aligned_row_pitch != tight_row_bytes, false};
                const size_t emit_src_size = static_cast<size_t>(direct_surface_bytes);
                for (const DirtyBandRun& run : runs) {
                    const texture_band_upload::EmitResult em = split_window_in_place
                        ? texture_band_upload::emit_split_window_linear_run(encoder, emit_desc, cpu_va, run.first, run.count, pad_scratch, &split_copied_bytes)
                        : texture_band_upload::emit_linear_run(encoder, emit_desc, src_data, emit_src_size, run.first, run.count, pad_scratch);
                    if (em.runs_emitted != 0) { count_work(Work::TextureUploads); note_upload(em.total_bytes); note_texture_upload(); }
                }
            }
            if (split_copied_bytes != 0) texture_budget().note_sync_copy(split_copied_bytes);
        }
        view.reset();
        bridge_->set_resident_mip_floor(resource_id, held_floor);
        return should_emit;
    }

    // Past the check for tiled / multi-subresource / converted / 3D textures: staging runs long,
    // so take a private copy into the bounded scratch pool (only after confirming non-zero &
    // changed) and release the arena lock.
    if (split_window_in_place) {
        streamed_residency::PartialReadResult partial{};
        if (!streamed_residency::read_texture_memory_best_effort(
                cpu_va, src_size, [&](size_t n) { return sync_scratch.ensure(n); }, &src_data, &src_size, &partial)) {
            sync_scratch.reset_size();
            return false;
        }
        texture_budget().note_sync_copy(src_size);
    } else if (view && view->held()) {
        uint8_t* copy = sync_scratch.ensure(src_size);
        std::memcpy(copy, src_data, src_size);
        texture_budget().note_sync_copy(src_size);
        src_data = copy;
    }
    view.reset();

    // Stage every placed subresource; only those whose texels changed since their last upload
    // are written (per-subresource dirty tracking), so one changed mip costs one upload. Inside a
    // 2D subresource only the changed bands of kUploadBandRows block rows are written (#691: a
    // glyph atlas the title fills a few glyphs at a time re-uploaded 16 MiB per new glyph); inside
    // a 3D subresource only the changed depth slices are written (#1747).
    uint32_t cap_floor = 0;
    const bool cap_eligible =
        whole_surface && tt.dimension == ResourceDimension::Texture2D && l.block_width > 1u && mips > 1u;
    if (cap_eligible) {
        cap_floor = cap_floor_for(w, h, mips, texture_budget().current_cap());
    }
    gfx10::TextureLayoutDesc surface_desc{};
    surface_desc.dxgi_format = tt.dxgi_format;
    surface_desc.width = w;
    surface_desc.height = h;
    surface_desc.depth = d;
    surface_desc.mip_levels = mips;
    surface_desc.d3d12_layout = tt.layout;
    surface_desc.array_size = d > 1u ? 1u : layers;

    struct Staged {
        Sub sub;
        uint32_t copy_w, copy_h, copy_d, row_pitch, rows;
        uint64_t hash;
        std::vector<uint8_t> bytes;         // owned staging bytes (empty when borrowing src_data)
        const uint8_t* borrowed = nullptr;  // non-null when referencing src_data directly
        size_t borrowed_size = 0;
        uint32_t src_row_bytes = 0;         // tight row stride when needs_row_pad is true
        bool needs_row_pad = false;         // true: borrowed has tight rows, pad to row_pitch on emit
        bool band_is_z = false;             // true: bands/runs index 3D depth slices; false: 2D row bands
        std::vector<uint64_t> bands;        // hash per band (2D rows) or per depth slice (3D)
        std::vector<DirtyBandRun> runs;     // units [first, first + count) to write

        const uint8_t* data() const { return bytes.empty() ? borrowed : bytes.data(); }
        size_t size() const { return bytes.empty() ? borrowed_size : bytes.size(); }
    };
    std::vector<Staged> staged;
    staged.reserve(subs.size());
    for (const Sub& sub : subs) {
        const size_t sub_idx = sub.mip + size_t{sub.slice} * mips;
        const uint64_t prev_sub_hash = sub_idx < tt.subresource_hashes.size() ? tt.subresource_hashes[sub_idx] : 0u;
        // Skip detiling, allocating, converting, and hashing top mips that will be dropped by the
        // current texture size cap (cap_floor can only stay equal or increase under hysteresis).
        if (sub.mip < cap_floor && prev_sub_hash == 0u) {
            continue;
        }
        // Fast path for unstreamed standard (non-tail) console-layout 2D/array/cubemap mips:
        // inspect the contiguous tiled/console-linear macro-block span in place before detiling.
        if (using_default_detile && is_tiled && whole_surface && d == 1u && prev_sub_hash == 0u) {
            const gfx10::MipPlacement mp = gfx10::mip_placement(surface_desc, sub.mip);
            if (mp.ok && !mp.in_tail && mp.slice_bytes > 0u && layers > 0u) {
                const uint64_t slice_stride = mp.surface_bytes / layers;
                const uint64_t mip_off = slice_stride * sub.slice + mp.macro_block_offset;
                if (mip_off <= src_size && mp.slice_bytes <= src_size - mip_off &&
                    all_zero_bytes(src_data + mip_off, static_cast<size_t>(mp.slice_bytes))) {
                    continue;
                }
            }
        }
        const uint32_t mw = std::max(1u, w >> sub.mip);
        const uint32_t mh = std::max(1u, h >> sub.mip);
        const uint32_t md = std::max(1u, d >> sub.mip);
        const uint32_t bx = (mw + l.block_width - 1u) / l.block_width;
        const uint32_t by = (mh + l.block_height - 1u) / l.block_height;
        const uint64_t row_bytes = uint64_t{bx} * l.block_bytes;
        const uint64_t row_pitch = align_up(row_bytes, 256u);
        Staged st{sub, bx * l.block_width, by * l.block_height, md, static_cast<uint32_t>(row_pitch), by, 0, {},
                  nullptr, 0, 0, false, false, {}, {}};
        bool detiled = false;
        if (is_tiled && detile_fn) {
            st.bytes.assign(static_cast<size_t>(row_pitch * by * md), 0);
            TextureDetileRequest req{};
            req.dxgi_format = tt.dxgi_format;
            req.width = w;
            req.height = h;
            req.depth = d;
            req.mip_levels = mips;
            req.layout = tt.layout;
            req.block_bytes = l.block_bytes;
            req.block_width = l.block_width;
            req.block_height = l.block_height;
            req.dst_row_pitch = st.row_pitch;
            req.array_size = whole_surface ? layers : 1u;
            req.mip = sub.mip;
            req.array_slice = sub.slice;
            detiled = detile_fn(req, src_data, src_size, st.bytes.data(), st.bytes.size());
            if (!detiled && (sub.mip != 0u || sub.slice != 0u)) {
                continue;  // the hook does not place this subresource
            }
            if (!detiled && !is_tiny) {
                return false;
            }
            if (!detiled) {
                st.bytes.clear();
            }
        }
        const uint8_t* linear_src = nullptr;
        uint64_t linear_src_pitch = row_pitch;
        if (!detiled) {
            const uint64_t slice_off = uint64_t{sub.slice} * tight_mip0_bytes;
            const uint64_t copy_src_stride = (explicit_pitch != 0u && sub.mip == 0u && sub.slice == 0u) ? explicit_pitch : row_bytes;
            if (convert_norm16 || convert_widen) {
                linear_src = src_data + static_cast<size_t>(slice_off);
                linear_src_pitch = copy_src_stride;
            } else if (row_pitch == copy_src_stride && slice_off + row_pitch * by * md <= src_size) {
                st.borrowed = src_data + static_cast<size_t>(slice_off);
                st.borrowed_size = static_cast<size_t>(row_pitch * by * md);
            } else if (single_linear_direct) {
                st.borrowed = src_data; st.borrowed_size = src_size;
                st.src_row_bytes = static_cast<uint32_t>(row_bytes); st.needs_row_pad = true;
            } else {
                const uint32_t total_rows = by * md;
                st.bytes.assign(static_cast<size_t>(row_pitch * total_rows), 0);
                for (uint32_t r = 0; r < total_rows; ++r) {
                    const size_t src_off = static_cast<size_t>(slice_off + r * copy_src_stride);
                    if (src_off + row_bytes <= src_size) {
                        std::memcpy(st.bytes.data() + static_cast<size_t>(r) * row_pitch,
                                    src_data + src_off, static_cast<size_t>(row_bytes));
                    }
                }
            }
        } else {
            linear_src = st.bytes.data();
            linear_src_pitch = row_pitch;
        }
        if (convert_norm16) {
            // Widen each row of 16-bit normalized components into the texture's float format.
            const size_t comps = static_cast<size_t>(row_bytes / 2u);
            const size_t out_bpc = mapping.format == pso::WgpuTextureFormat::R32Float ||
                                           mapping.format == pso::WgpuTextureFormat::Rg32Float ||
                                           mapping.format == pso::WgpuTextureFormat::Rgba32Float
                                       ? 4u
                                       : 2u;
            const uint64_t out_pitch = align_up(comps * out_bpc, 256u);
            std::vector<uint8_t> converted(static_cast<size_t>(out_pitch * by * md), 0);
            for (uint32_t r = 0; r < by * md; ++r) {
                pso::convert_norm16_texels(static_cast<pso::DxgiFormat>(tt.dxgi_format), mapping.format,
                                           linear_src + static_cast<size_t>(r) * linear_src_pitch, comps,
                                           converted.data() + static_cast<size_t>(r) * out_pitch);
            }
            st.bytes = std::move(converted);
            st.row_pitch = static_cast<uint32_t>(out_pitch);
        }
        if (convert_widen) {
            const size_t texels_per_row = static_cast<size_t>(row_bytes / widen_spec.src_bpp);
            const uint64_t out_pitch = align_up(uint64_t{texels_per_row} * widen_spec.dst_bpp, 256u);
            std::vector<uint8_t> converted(static_cast<size_t>(out_pitch * by * md), 0);
            for (uint32_t r = 0; r < by * md; ++r) {
                widen_cpu_texels(static_cast<pso::DxgiFormat>(tt.dxgi_format), mapping.format,
                                 linear_src + static_cast<size_t>(r) * linear_src_pitch, texels_per_row,
                                 converted.data() + static_cast<size_t>(r) * out_pitch);
            }
            st.bytes = std::move(converted);
            st.row_pitch = static_cast<uint32_t>(out_pitch);
        }
        if (st.copy_d > 1u) {
            // 3D subresource: per-depth-slice dirty tracking so sparse 3D volume updates only upload
            // the modified Z slices (#1747).
            st.band_is_z = true;
            const size_t active_row_stride = st.needs_row_pad ? size_t{st.src_row_bytes} : size_t{st.row_pitch};
            const size_t slice_stride = size_t{st.rows} * active_row_stride;
            st.hash = hash_dirty_bands(st.data(), st.copy_d, /*band_units=*/1u, slice_stride, slice_stride, &st.bands);
        } else if (st.copy_d == 1u && st.rows > kUploadBandRows) {
            const size_t active_row_stride = st.needs_row_pad ? size_t{st.src_row_bytes} : size_t{st.row_pitch};
            st.hash = hash_dirty_bands(st.data(), st.rows, kUploadBandRows, active_row_stride, active_row_stride,
                                       &st.bands);
        } else {
            st.hash = content_hash(st.data(), st.size());
        }
        staged.push_back(std::move(st));
    }

    uint32_t held_floor = 0;
    // Host reallocation (see gpu/texture_budget.h): set below when the host texture is re-created.
    bool host_recreate = false;
    GpuCreateTexture2Payload recreate{};
    uint32_t host_floor_now = 0;
    int64_t saved_delta = 0;
    uint64_t host_new_bytes = 0;
    const bool single_known_nonzero =
        !tt.ever_uploaded &&
        (single_linear_direct || (single_console_linear_direct && src_size == console_linear_bytes));
    {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        const auto it = tracked_textures_.find(resource_id);
        if (it == tracked_textures_.end()) {
            return false;
        }
        TrackedTexture& cur = it->second;
        if (cur.recreate_submission != 0 && t_submission != 0) {
            // Another submission re-created the host texture and is not submitted yet: writes made for
            // the new allocation could reach the executor first and name levels the old one lacks
            // (WriteTexture mipLevel out of bounds), or land shifted. A pass after it uploads them.
            cur.dirty_slots.mark_all();
            cur.view_checked = false;
            cur.last_upload_hash = 0;
            return false;
        }
        if (cur.has_create && cur.host_floor != 0 && !cap_eligible) {
            cap_floor = cur.host_floor;  // a partial pass cannot refill a shrunk host texture: keep it
        }
        if (cur.has_create && cap_eligible && cap_floor != cur.host_floor) {
            // Not while another submission in flight holds writes made for the current allocation.
            bool change = cur.inflight_writers == 0;
            const auto chain = [&](uint32_t floor) {
                return texture_chain_bytes(w, h, 1u, mips, l.block_width, l.block_height, l.block_bytes, floor, layers);
            };
            if (change && cap_floor < cur.host_floor) {
                // Hysteresis: grow back only while the larger texture still fits the tier its cap came from.
                const uint64_t extra = chain(cap_floor) - chain(cur.host_floor);
                change = texture_budget().restore_fits(w, h, mips, cap_floor, extra);
            }
            if (change) {
                const uint64_t new_chain = chain(cap_floor);
                const uint64_t saved = chain(0) - new_chain;
                saved_delta = static_cast<int64_t>(saved) - static_cast<int64_t>(cur.host_saved_bytes);
                host_new_bytes = new_chain;
                cur.host_saved_bytes = saved;
                cur.host_floor = cap_floor;
                recreate = cur.create;
                recreate.width = std::max(1u, w >> cap_floor);
                recreate.height = std::max(1u, h >> cap_floor);
                recreate.mip_levels = mips - cap_floor;
                host_recreate = true;
                // The new allocation is empty: every held level is uploaded again.
                std::fill(cur.subresource_hashes.begin(), cur.subresource_hashes.end(), 0u);
                for (auto& b : cur.subresource_bands) {
                    b.clear();
                }
                cur.last_upload_hash = 0;
            } else {
                cap_floor = cur.host_floor;
            }
        }
        host_floor_now = cur.has_create ? cur.host_floor : 0u;
        // Backlog 37: the size cap loosened since the last pass, so dropped top levels are due again.
        const bool cap_restore = cap_floor < cur.cap_floor_applied;
        const bool was_ever_uploaded = cur.ever_uploaded;
        if (!cur.host_evicted && cur.ever_uploaded && cur.last_upload_hash != 0 &&
            cur.last_upload_hash == hash && !cap_restore) {
            if (view_tracked) {
                cur.view_checked = true;
                cur.view_checked_cap = texture_budget().current_cap();
                cur.view_gpu_map_gen = gpu_map_gen_before_read;
            }
            if (cur.window_indexed && cur.window_indexed_va == cpu_va && cur.window_indexed_size == primary_size) {
                if (needs_window_checked) cur.window_checked = true;
                if (!new_slot_hashes.empty()) cur.slot_hashes = std::move(new_slot_hashes);
            }
            return false;
        }
        cur.last_upload_hash = hash;
        cur.ever_uploaded = true;
        cur.host_evicted = false;
        if (view_tracked) {
            cur.view_checked = true;
            cur.view_checked_cap = texture_budget().current_cap();
            cur.view_gpu_map_gen = gpu_map_gen_before_read;
        }
        if (cur.window_indexed && cur.window_indexed_va == cpu_va && cur.window_indexed_size == primary_size) {
            if (needs_window_checked) cur.window_checked = true;
            if (!new_slot_hashes.empty()) cur.slot_hashes = std::move(new_slot_hashes);
        }
        cur.subresource_hashes.resize(size_t{mips} * layers, 0);
        cur.subresource_bands.resize(size_t{mips} * layers);
        if (cap_restore) {
            texture_budget().note_restored();
        }
        const uint32_t prev_cap_floor = cur.cap_floor_applied;
        cur.cap_floor_applied = cap_floor;
        auto out = staged.begin();
        for (Staged& st : staged) {
            const size_t index = st.sub.mip + size_t{st.sub.slice} * mips;
            uint64_t& seen = cur.subresource_hashes[index];
            if (st.sub.mip < cap_floor && seen == 0) {
                continue;  // dropped top level under memory pressure: lower resolution, never uploaded
            }
            std::vector<uint64_t>& prev = cur.subresource_bands[index];
            if (seen == st.hash) {
                continue;  // unchanged
            }
            if (seen == 0 && !(was_ever_uploaded && subs.size() == 1u) && !single_known_nonzero &&
                all_zero_bytes(st.data(), st.size())) {
                continue;  // still zero as the GPU texture was created
            }
            const uint32_t total_units = st.band_is_z ? st.copy_d : st.rows;
            const uint32_t band_units = st.band_is_z ? 1u : kUploadBandRows;
            if (!st.bands.empty()) {
                if (seen != 0 && prev.size() == st.bands.size()) {
                    compute_dirty_band_runs(prev, st.bands, total_units, band_units, /*zero_mask=*/nullptr, &st.runs);
                } else if (st.band_is_z && seen == 0 && (!was_ever_uploaded || host_recreate)) {
                    // Initial upload of a freshly zero-initialized 3D GPU texture: skip all-zero Z slices
                    // while still recording every slice hash in `prev` so future writes trigger uploads.
                    std::vector<uint8_t> zero_mask(st.bands.size(), 0u);
                    const size_t active_row_stride =
                        st.needs_row_pad ? size_t{st.src_row_bytes} : size_t{st.row_pitch};
                    const size_t unit_stride = size_t{st.rows} * active_row_stride;
                    const uint8_t* ptr = st.data();
                    for (uint32_t b = 0; b < st.bands.size(); ++b) {
                        if (all_zero_bytes(ptr + size_t{b} * unit_stride, unit_stride)) {
                            zero_mask[b] = 1u;
                        }
                    }
                    static const std::vector<uint64_t> kEmptyPrev;
                    compute_dirty_band_runs(kEmptyPrev, st.bands, total_units, band_units, &zero_mask, &st.runs);
                }
            }
            if (st.runs.empty()) {
                st.runs.push_back(DirtyBandRun{0u, total_units});
            }
            prev = st.bands;
            seen = st.hash;
            if (&*out != &st) {
                *out = std::move(st);
            }
            ++out;
        }
        staged.erase(out, staged.end());
        if ((cur.has_create || cur.evictable_placed) && t_submission != 0 && (host_recreate || !staged.empty())) {
            ++cur.inflight_writers;  // one pass per submission (synced_submission)
            if (host_recreate) {
                cur.recreate_submission = t_submission;
            }
            t_inflight_textures.push_back(resource_id);
        }
        held_floor = bridge::held_mip_floor(cur.subresource_hashes, mips, layers, cur.streamable);
        if (cap_floor != 0) {
            held_floor = std::max(held_floor, cap_floor);
            if (cap_floor > prev_cap_floor) {
                texture_budget().note_capped(
                    cap_floor - prev_cap_floor,
                    texture_chain_bytes(w, h, 1u, cap_floor, l.block_width, l.block_height, l.block_bytes,
                                        prev_cap_floor, layers));
            }
        }
    }
    if (host_recreate) {
        replace_host_texture(recreate, encoder);
        bridge_->set_host_mip_offset(resource_id, host_floor_now);
        texture_budget().note_host_realloc(saved_delta);
        texture_budget().update_texture_bytes(resource_id, host_new_bytes);
    }
    // G66 partly-held mip chains: views of the texture start at its first held level.
    bridge_->set_resident_mip_floor(resource_id, held_floor);

    for (const Staged& st : staged) {
        if (st.sub.mip < host_floor_now) {
            continue;  // a level the capped host texture lacks
        }
        texture_band_upload::LinearEmitDesc emit_desc{};
        emit_desc.resource_id = resource_id;
        emit_desc.mip_level = st.sub.mip - host_floor_now;
        emit_desc.array_slice = st.sub.slice;
        emit_desc.copy_w = st.copy_w;
        emit_desc.copy_h = st.copy_h;
        emit_desc.copy_d = st.copy_d;
        emit_desc.rows = st.rows;
        emit_desc.block_height = st.rows != 0 ? (st.copy_h / st.rows) : 1u;
        emit_desc.row_pitch = st.row_pitch;
        emit_desc.src_row_bytes = st.src_row_bytes;
        emit_desc.needs_row_pad = st.needs_row_pad;
        emit_desc.band_is_z = st.band_is_z;
        for (const DirtyBandRun& run : st.runs) {
            const auto em = texture_band_upload::emit_linear_run(encoder, emit_desc, st.data(), st.size(), run.first,
                                                                 run.count, pad_scratch);
            if (em.runs_emitted != 0) {
                count_work(Work::TextureUploads);
                note_upload(em.total_bytes);
                note_texture_upload();
            }
        }
    }
    return !staged.empty();
}

void Device::note_address_texture_evicted(const AddressTextureKey& key) {
    if (evicted_address_keys_.size() >= kMaxEvictedAddressKeys) {
        evicted_address_keys_.clear();
    }
    evicted_address_keys_.insert(AddressTextureKeyHash{}(key));
    small_texture_pool().note_address_eviction();
}

void Device::reclaim_texture_budget_locked(uint64_t incoming_bytes, uint64_t cur_frame, CommandEncoder& drop,
                                           std::vector<EvictedTextureCreate>& evicted_placed,
                                           std::span<const uint32_t> sorted_protected_ids,
                                           std::vector<uint32_t>* address_teardown) {
    const ScopedNs locked_time(last_reclaim_locked_ns_);
    // Parked large textures stay counted in the budget: give them back before the use nears the
    // size-cap tiers or LRU reclamation, so they never cost a live texture its top levels.
    if (const uint64_t parked_large = large_texture_pool().stats().parked_bytes; parked_large != 0) {
        const TextureBudgetStats tb = texture_budget().stats();
        const uint64_t limit = tb.budget_bytes / 100u * kLargeTexturePoolBudgetPercent;
        if (tb.budget_bytes != 0 && tb.used_bytes + incoming_bytes > limit) {
            const uint64_t over = tb.used_bytes + incoming_bytes - limit;
            std::vector<uint32_t> ids; std::vector<uint64_t> bytes;
            large_texture_pool().trim(UINT32_MAX, parked_large - std::min(parked_large, over), &ids, &bytes);
            for (uint64_t b : bytes) texture_budget().note_destroyed(b);
            bridge_->unregister_resources(ids);
            for (const uint32_t id : ids) bridge_->destroy_or_defer_resource(id, drop);
        }
    }
    // A reclaim that found nothing evictable this frame is not repeated per texture create (#2419).
    if (const uint64_t reclaim_goal = texture_budget().bytes_to_reclaim(incoming_bytes);
        reclaim_goal != 0u && !texture_budget().reclaim_exhausted(cur_frame, incoming_bytes)) {
        constexpr uint32_t kLruReclaimMaxCandidates = 512u;
        struct PlacedVictim { uint32_t id = 0; GpuCreateTexture2Payload create{}; bridge::TextureInfo info{}; uint32_t va_owner = 0; };
        std::vector<uint32_t> victim_ids, address_victim_ids;
        std::vector<PlacedVictim> placed_victims;
        struct ParkedSmall { uint32_t id; uint64_t bytes; SmallTextureShape shape; };
        std::vector<ParkedSmall> parked_small;
        const bool allow_small_park = gpu_texture_clear() && !texture_budget().over_hard_ceiling(incoming_bytes);
        const uint64_t small_park_cap = texture_budget().stats().budget_bytes / 10u;
        uint64_t small_parked_bytes = allow_small_park ? small_texture_pool().stats().parked_bytes : UINT64_MAX;
        bool capped = false;  // some pass stopped at kLruReclaimMaxCandidates, not at the LRU's end
        auto is_protected = [&](uint32_t id) -> bool {
            return !sorted_protected_ids.empty() &&
                   std::binary_search(sorted_protected_ids.begin(), sorted_protected_ids.end(), id);
        };
        auto evict_pass = [&](uint64_t goal, uint64_t min_age_frames) -> size_t {
            constexpr uint32_t kMaxScanRounds = 8u;
            size_t evicted = 0u;
            uint64_t reclaimed_bytes = 0u;
            uint64_t after_tick = 0u;
            for (uint32_t round = 0u;
                 round < kMaxScanRounds && evicted < kLruReclaimMaxCandidates && reclaimed_bytes < goal; ++round) {
                std::vector<LruEvictCandidate> candidates;
                {
                    // Filter out protected / in-frame / recorded textures inside the LRU tail walk
                    // before counting toward `goal` or `max_candidates` so cold evictable textures
                    // behind them are never starved. Lock order: address_textures_mutex_ ->
                    // retire_mutex_ (ResourceUseScan) -> lru_mutex_ -> a recorded-count shard (leaf):
                    // is_resource_recorded is one device-wide count lookup, not a walk over every
                    // command-list bridge (#2419).
                    const bridge::StateBridgeDevice::ResourceUseScan use_scan(*bridge_);
                    struct AcceptCtx {
                        const bridge::StateBridgeDevice* bridge;
                        const bridge::StateBridgeDevice::ResourceUseScan* use_scan;
                        std::span<const uint32_t> sorted_protected_ids;
                    } ctx{bridge_.get(), &use_scan, sorted_protected_ids};
                    auto accept_fn = [](uint32_t id, void* raw) -> bool {
                        const auto* c = static_cast<const AcceptCtx*>(raw);
                        if (!c->sorted_protected_ids.empty() &&
                            std::binary_search(c->sorted_protected_ids.begin(), c->sorted_protected_ids.end(), id)) {
                            return false;
                        }
                        if (c->use_scan->in_frame(id)) {
                            return false;
                        }
                        return !c->bridge->is_resource_recorded(id);
                    };
                    const uint64_t need = goal - reclaimed_bytes;
                    const uint32_t cap = static_cast<uint32_t>(kLruReclaimMaxCandidates - evicted);
                    candidates = texture_budget().select_eviction_candidates_filtered(
                        cur_frame, need, cap, min_age_frames, accept_fn, &ctx, after_tick);
                }
                if (candidates.empty()) {
                    break;
                }
                after_tick = candidates.back().last_used_tick;
                victim_ids.reserve(victim_ids.size() + candidates.size());
                size_t round_skipped = 0u;
                for (const LruEvictCandidate& cand : candidates) {
                    if (is_protected(cand.resource_id) ||
                        bridge_->is_resource_used_in_frame(cand.resource_id) ||
                        bridge_->is_resource_recorded(cand.resource_id)) {
                        ++round_skipped;
                        continue;
                    }
                    bridge::TextureInfo saved_info{};
                    const bool has_info = bridge_->texture_info(cand.resource_id, &saved_info);
                    if (has_info && (saved_info.swapchain || saved_info.render_target ||
                                     saved_info.depth_stencil || saved_info.storage)) {
                        ++round_skipped;
                        continue;
                    }
                    const auto key_it = address_texture_keys_.find(cand.resource_id);
                    const auto victim_it = key_it != address_texture_keys_.end()
                                               ? address_textures_.find(key_it->second)
                                               : address_textures_.end();
                    if (victim_it != address_textures_.end() && victim_it->second.id == cand.resource_id) {
                        const uint32_t victim = victim_it->second.id;
                        const uint64_t victim_bytes = victim_it->second.budget_bytes;
                        const SmallTextureShape victim_shape = victim_it->second.shape;
                        const uint64_t freed = victim_bytes != 0 ? victim_bytes : cand.bytes;
                        if (victim_it->second.counted_resident) {
                            address_texture_resident_bytes_ -= std::min(address_texture_resident_bytes_, victim_bytes);
                        }
                        note_address_texture_evicted(victim_it->first);
                        address_texture_keys_.erase(victim);
                        address_textures_.erase(victim_it);
                        bool park_small = allow_small_park && victim_bytes != 0 && victim_bytes <= kSmallTextureMaxBytes &&
                                          small_parked_bytes + victim_bytes <= small_park_cap;
                        if (park_small) {
                            std::shared_lock<std::shared_mutex> tl(tracked_textures_mutex_);
                            const auto t = tracked_textures_.find(victim);
                            park_small = t == tracked_textures_.end() ||
                                         (t->second.host_floor == 0 && t->second.host_saved_bytes == 0 && t->second.recreate_submission == 0);
                        }
                        if (park_small) {
                            untrack_guest_texture(victim, 0);
                            small_parked_bytes += victim_bytes;
                            victim_ids.push_back(victim);
                            parked_small.push_back(ParkedSmall{victim, victim_bytes, victim_shape});
                        } else {
                            untrack_guest_texture(victim, victim_bytes);
                            texture_budget().note_lru_evicted(victim, freed);
                            victim_ids.push_back(victim);
                            address_victim_ids.push_back(victim);
                            reclaimed_bytes += freed;
                        }
                        ++evicted;
                        continue;
                    }
                    // Lossless LRU eviction of cold read-only CreatePlacedResource / CreateCommittedResource
                    // textures backed by guest virtual memory (#2419, #663): destroy the host texture and
                    // re-park its CreateTexture2 packet in deferred_creates_ so the next bind transparently
                    // re-materializes and re-uploads all mips at 100% full resolution from gpu_va.
                    if (!has_info) {
                        ++round_skipped;
                        continue;
                    }
                    GpuCreateTexture2Payload create_payload{};
                    bool can_evict_placed = false;
                    {
                        std::unique_lock<std::shared_mutex> tracked_lock(tracked_textures_mutex_);
                        const auto tit = tracked_textures_.find(cand.resource_id);
                        if (tit != tracked_textures_.end()) {
                            TrackedTexture& tt = tit->second;
                            if (tt.evictable_placed && !tt.host_evicted && tt.inflight_writers == 0u &&
                                tt.recreate_submission == 0u && tt.host_floor == 0u && tt.host_saved_bytes == 0u &&
                                copy_destinations_.count(cand.resource_id) == 0u &&
                                readback_owned_.count(cand.resource_id) == 0u) {
                                create_payload = tt.create;
                                tt.host_evicted = true;
                                tt.ever_uploaded = false;
                                tt.last_upload_hash = 0;
                                tt.cap_floor_applied = 0;
                                tt.synced_submission = 0;
                                tt.subresource_hashes.clear();
                                tt.subresource_bands.clear();
                                tt.slot_hashes.clear();
                                tt.window_checked = false;
                                tt.dirty_slots.mark_all();
                                tt.streaming_full_frames = 0;
                                tt.view_checked = false;
                                bump_texture_sync_generation();
                                can_evict_placed = true;
                            }
                        }
                    }
                    if (!can_evict_placed) { ++round_skipped; continue; }
                    if (!texture_budget().note_lru_evicted_to_pending(cand.resource_id, cand.bytes)) {
                        std::unique_lock<std::shared_mutex> tracked_lock(tracked_textures_mutex_);
                        if (const auto tit = tracked_textures_.find(cand.resource_id); tit != tracked_textures_.end()) tit->second.host_evicted = false;
                        ++round_skipped; continue;
                    }
                    const uint32_t va_owner = saved_info.gpu_va != 0 ? bridge_->texture_at(saved_info.gpu_va) : 0u;
                    victim_ids.push_back(cand.resource_id);
                    placed_victims.push_back(PlacedVictim{cand.resource_id, create_payload, saved_info, va_owner});
                    reclaimed_bytes += cand.bytes;
                    ++evicted;
                }
                if (round_skipped == 0u) break;
            }
            capped = capped || evicted >= kLruReclaimMaxCandidates;
            return evicted;
        };
        auto is_critical_or_over_budget = [&]() -> bool {
            if (texture_budget().current_pressure_tier() == BudgetPressureTier::Critical) return true;
            const TextureBudgetStats tb = texture_budget().stats();
            return tb.budget_bytes != 0u && (tb.used_bytes >= tb.budget_bytes || incoming_bytes >= tb.budget_bytes - tb.used_bytes);
        };
        constexpr uint32_t kMaxCriticalBatches = 4u;
        for (uint32_t batch = 0u, cold_done = 0u; batch < kMaxCriticalBatches && !cold_done; ++batch) {
            const uint64_t cold_goal = texture_budget().bytes_to_reclaim(incoming_bytes);
            if (cold_goal == 0u || evict_pass(cold_goal, kTextureLruDefaultProtectFrames) == 0u || !is_critical_or_over_budget()) cold_done = 1u;
        }
        // Pass 3: over hard ceiling fall back to min_age_frames = 0 (still protecting in-frame/recorded).
        for (uint32_t batch = 0u; batch < kMaxCriticalBatches; ++batch) {
            const uint64_t remaining_goal = texture_budget().bytes_to_reclaim(incoming_bytes);
            if (remaining_goal == 0u || !texture_budget().over_hard_ceiling(incoming_bytes)) break;
            if (evict_pass(remaining_goal, /*min_age_frames=*/0u) == 0u) break;
        }

        // A reclaim that walked the whole LRU and still missed its goal latches too: the next texture
        // create of this frame would walk the same entries again and find the same few (#2419).
        if (victim_ids.empty() || (!capped && texture_budget().bytes_to_reclaim(incoming_bytes) != 0u)) {
            texture_budget().note_reclaim_exhausted(cur_frame);
        }
        if (!victim_ids.empty()) {
            if (address_teardown != nullptr) {
                victim_ids.clear();
                for (const PlacedVictim& pv : placed_victims) victim_ids.push_back(pv.id);
                for (const ParkedSmall& ps : parked_small) victim_ids.push_back(ps.id);
                address_teardown->insert(address_teardown->end(), address_victim_ids.begin(), address_victim_ids.end());
            }
            bridge_->unregister_resources(victim_ids);
            if (!parked_small.empty()) {
                std::vector<uint32_t> pe; std::vector<uint64_t> peb;
                for (const ParkedSmall& ps : parked_small) {
                    if (!small_texture_pool().release(ps.shape, ps.id, ps.bytes, &pe, &peb)) {
                        texture_budget().note_lru_evicted(ps.id, ps.bytes);
                        texture_budget().note_destroyed(ps.bytes);
                        bridge_->destroy_or_defer_resource(ps.id, drop);
                    }
                }
                if (!pe.empty()) {
                    for (uint64_t b : peb) texture_budget().note_destroyed(b);
                    bridge_->unregister_resources(pe);
                    for (uint32_t id : pe) bridge_->destroy_or_defer_resource(id, drop);
                }
            }
            for (const PlacedVictim& pv : placed_victims) {
                bridge_->register_texture(pv.id, pv.info);
                if (pv.va_owner != 0 && pv.va_owner != pv.id) {
                    bridge::TextureInfo owner_info{};
                    if (bridge_->texture_info(pv.va_owner, &owner_info)) bridge_->register_texture(pv.va_owner, owner_info);
                }
            }
            if (address_teardown == nullptr) {
                for (const uint32_t victim : address_victim_ids) bridge_->destroy_or_defer_resource(victim, drop);
            }
            evicted_placed.reserve(evicted_placed.size() + placed_victims.size());
            for (const PlacedVictim& pv : placed_victims) {
                bridge_->destroy_or_defer_resource(pv.id, drop);
                evicted_placed.push_back(EvictedTextureCreate{pv.id, pv.create});
            }
        }
    }
}

void Device::reset_evicted_texture_upload_state(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
    const auto it = tracked_textures_.find(resource_id);
    if (it == tracked_textures_.end()) {
        return;
    }
    TrackedTexture& tt = it->second;
    if (!tt.evictable_placed || tt.host_evicted) {
        return;
    }
    tt.host_evicted = true;
    tt.ever_uploaded = false;
    tt.last_upload_hash = 0;
    tt.cap_floor_applied = 0;
    tt.synced_submission = 0;
    tt.subresource_hashes.clear();
    tt.subresource_bands.clear();
    tt.slot_hashes.clear();
    tt.window_checked = false;
    tt.dirty_slots.mark_all();
    tt.streaming_full_frames = 0;
    tt.view_checked = false;
    bump_texture_sync_generation();
}

bool Device::reclaim_texture_budget_after_materialize(MaterializedIds& materialized, bool flush_now) {
    // Fast lock-free atomic check: zero mutexes and zero heap allocations when under budget.
    if (texture_budget().bytes_to_reclaim(0u) == 0u || !bridge_) {
        return false;
    }
    std::span<uint32_t> ids = materialized.span();
    std::sort(ids.begin(), ids.end());
    const auto unique_end = std::unique(ids.begin(), ids.end());
    const std::span<const uint32_t> protected_ids(ids.data(), static_cast<size_t>(unique_end - ids.begin()));
    const uint64_t cur_frame = present_epoch();
    CommandEncoder drop;
    std::vector<EvictedTextureCreate> evicted_placed;
    std::vector<uint32_t> address_teardown;
    bool advanced_frame = false;
    bool has_drop = false;
    {
        std::lock_guard<std::mutex> lock(address_textures_mutex_);
        advanced_frame = bridge_->advance_present_frame(presents(), drop);
        reclaim_texture_budget_locked(/*incoming_bytes=*/0u, cur_frame, drop, evicted_placed, protected_ids,
                                      &address_teardown);
        has_drop = drop.size() != 0;
        if (!evicted_placed.empty()) {
            commit_evicted_textures_locked(drop, evicted_placed);
            drop = CommandEncoder{};
        }
    }
    if (!address_teardown.empty()) {
        teardown_evicted_address_textures(address_teardown, drop);
        has_drop = has_drop || drop.size() != 0;
    }
    if (!has_drop) {
        return advanced_frame;
    }
    if (flush_now) {
        // Flush DestroyResource packets to the sink immediately after releasing
        // address_textures_mutex_ (whether frame_open_ is true or false), draining
        // next_submission_ first under submit_mutex_ so:
        //   1) evicted placed-texture DestroyResource packets (queued by
        //      commit_evicted_textures_locked with pending_evict_destroy = true) reach the sink
        //      immediately and clear pending_evict_destroy before any subsequent submission can
        //      re-materialize CreateTexture2(id), and
        //   2) any CreateTexture2 queued earlier in next_submission_ precedes DestroyResource in
        //      `drop`.
        MaterializedIds flushed_materialized;
        {
            os::lock_with_span(submit_mutex_, os::SpanKind::D3dLock);
            std::lock_guard<std::mutex> lock(submit_mutex_, std::adopt_lock);
            emit_next_submission_locked(&flushed_materialized);
            if (drop.size() != 0) {
                emit_locked(drop.data(), drop.size(), &flushed_materialized);
            }
        }
        if (!flushed_materialized.empty() && bridge_) {
            bridge_->note_resources_used(flushed_materialized.span());
        }
    } else if (drop.size() != 0) {
        submit_with_next(drop);
    }
    return advanced_frame;
}

void Device::reclaim_texture_budget_for_created(uint32_t created_id) {
    if (texture_budget().bytes_to_reclaim(0u) == 0u || !bridge_) {
        return;
    }
    MaterializedIds ids;
    if (created_id != 0) {
        ids.push_back(created_id);
    }
    (void)reclaim_texture_budget_after_materialize(ids, /*flush_now=*/true);
}

uint32_t Device::ensure_address_texture(uint64_t gpu_va, uint32_t dxgi_format, uint32_t width, uint32_t height,
                                        uint32_t depth, uint32_t mip_levels, uint32_t d3d12_layout,
                                        GpuTextureDimension dim, bool uav, bool defer_if_enabled,
                                        uint32_t explicit_row_pitch) {
    if (gpu_va == 0 || width < 1u || height < 1u || width > 16384u || height > 16384u) {
        return 0;
    }
    const uint32_t safe_height = dim == GpuTextureDimension::Dim1D ? 1u : height;
    const uint32_t safe_depth = std::max<uint32_t>(1u, depth);
    if (safe_depth > 2048u) {
        return 0;
    }
    uint32_t max_mips = 1u;
    uint32_t extent = std::max<uint32_t>(width, safe_height);
    if (dim == GpuTextureDimension::Dim3D) {
        extent = std::max<uint32_t>(extent, safe_depth);
    }
    while (extent > 1u) {
        extent >>= 1u;
        ++max_mips;
    }
    const uint32_t safe_mips = mip_levels == 0u ? max_mips : std::min<uint32_t>(mip_levels, max_mips);

    // A texture known only by a view is never a render target: SampledOnly.
    const pso::TextureFormatMapping mapping = pso::map_texture_format(
        static_cast<pso::DxgiFormat>(dxgi_format), pso::FormatUsage::SampledOnly, bridge_->options().features);
    if (!mapping.supported() || pso::has_depth_aspect(mapping.format) || pso::has_stencil_aspect(mapping.format)) {
        return 0;
    }

    AddressTextureKey key{gpu_va, dxgi_format, width, safe_height, safe_depth, safe_mips, d3d12_layout,
                          explicit_row_pitch, static_cast<uint8_t>(dim)};

    const DxgiFormatLayout shape_layout = dxgi_format_layout(dxgi_format);
    const DxgiFormatLayout host_layout = wgpu_format_block_layout(mapping.format);
    const DxgiFormatLayout& effective_layout =
        (host_layout.known && host_layout.block_bytes != 0) ? host_layout : shape_layout;
    const bool is3d_tex = dim == GpuTextureDimension::Dim3D;
    const uint64_t chain_bytes =
        effective_layout.known && effective_layout.block_bytes != 0
            ? texture_chain_bytes(width, safe_height, is3d_tex ? safe_depth : 1u, safe_mips,
                                  effective_layout.block_width, effective_layout.block_height,
                                  effective_layout.block_bytes, 0u, is3d_tex ? 1u : safe_depth)
            : 0u;
    const uint64_t cur_frame = present_epoch();

    // Declared before the lock: tears the reclaim's address victims down after the unlock (#2419).
    struct DeferredTeardown {
        Device& device;
        std::vector<uint32_t> ids;
        ~DeferredTeardown() { device.teardown_evicted_address_textures(ids); }
    } deferred_teardown{*this, {}};
    std::lock_guard<std::mutex> lock(address_textures_mutex_);
    const auto it = address_textures_.find(key);
    if (it != address_textures_.end()) {
        it->second.last_use = ++address_texture_tick_;
        texture_budget().touch_texture(it->second.id, cur_frame);
        return it->second.id;
    }
    const bool defer_this = defer_if_enabled && options_.defer_gpu_objects;
    // O36 / G70 (#691) / G82 (#1747): VRAM-budget LRU reclamation + bounded count LRU.
    // Reclaim cold address textures when VRAM pressure crosses the hysteresis trigger threshold,
    // then enforce the entry count ceiling. Prefer evicting textures not used in the current frame,
    // and defer DestroyResource until after Present for any in-frame victim.
    CommandEncoder drop;
    bridge_->advance_present_frame(presents(), drop);
    // A deferred descriptor allocates no host texture yet (resident = false), so it must not trim
    // parked pool textures or trigger VRAM-pressure eviction of live resident textures.
    if (!defer_this) {
        std::vector<EvictedTextureCreate> evicted_placed;
        reclaim_texture_budget_locked(chain_bytes, cur_frame, drop, evicted_placed, {}, &deferred_teardown.ids);
        if (!evicted_placed.empty()) {
            commit_evicted_textures_locked(drop, evicted_placed);
            drop = CommandEncoder{};
        }
    }
    const bool over_count = address_textures_.size() >= kMaxAddressTextures;
    const bool over_bytes = !defer_this && chain_bytes != 0u && address_texture_bytes_stuck_epoch_ != cur_frame &&
                            address_texture_resident_bytes_ + chain_bytes > kMaxAddressTextureBytes;
    if (over_count || over_bytes) {
        // Drop least recently used entries in one pass (count cap or 512 MiB resident byte cap).
        struct Candidate {
            decltype(address_textures_)::iterator it;
            bool in_frame, pending, resident;
            uint64_t use;
        };
        std::vector<Candidate> candidates;
        std::vector<uint32_t> scan_ids;
        candidates.reserve(address_textures_.size());
        scan_ids.reserve(address_textures_.size());
        {
            const bridge::StateBridgeDevice::ResourceUseScan use_scan(*bridge_);
            for (auto i = address_textures_.begin(); i != address_textures_.end(); ++i) {
                const uint32_t cid = i->second.id;
                scan_ids.push_back(cid);
                candidates.push_back(Candidate{i, use_scan.in_frame(cid), false, i->second.counted_resident,
                                               std::max(i->second.last_use, use_scan.last_use_tick(cid))});
            }
        }
        {
            std::vector<uint8_t> pending_flags(scan_ids.size(), 0u);
            query_deferred_creates(scan_ids, pending_flags.data());
            for (size_t i = 0; i < candidates.size(); ++i) candidates[i].pending = pending_flags[i] != 0u;
        }
        const size_t keep = kMaxAddressTextures - std::min(kAddressTextureEvictBatch, kMaxAddressTextures);
        const size_t max_evict = over_count
            ? std::min(candidates.size(), candidates.size() - std::min(candidates.size(), keep) + 1u)
            : std::min(candidates.size(), kAddressTextureEvictBatch);
        const auto older = [over_count](const Candidate& a, const Candidate& b) {
            if (a.in_frame != b.in_frame) return !a.in_frame;
            if (over_count) {
                if (a.pending != b.pending) return a.pending;
            } else {
                const bool ar = a.resident && !a.pending, br = b.resident && !b.pending;
                if (ar != br) return ar;
                const bool abig = a.it->second.budget_bytes > kSmallTextureMaxBytes;
                const bool bbig = b.it->second.budget_bytes > kSmallTextureMaxBytes;
                if (abig != bbig) return abig;
            }
            return a.use < b.use;
        };
        std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(max_evict),
                          candidates.end(), older);
        struct Victim {
            uint32_t id;
            AddressTextureEntry entry;
            bool in_frame, recorded, pending, shrunk;
        };
        std::vector<Victim> victims;
        std::vector<uint32_t> victim_ids;
        victims.reserve(max_evict);
        victim_ids.reserve(max_evict);
        for (size_t v = 0; v < max_evict; ++v) {
            if (!over_count) {
                if (address_texture_resident_bytes_ + chain_bytes <= kAddressTextureBytesLowWater) break;
                if (candidates[v].in_frame || !candidates[v].resident || candidates[v].pending) break;
            }
            const auto oldest = candidates[v].it;
            Victim victim{oldest->second.id, oldest->second, candidates[v].in_frame,
                          bridge_->is_resource_recorded(oldest->second.id), candidates[v].pending, false};
            {
                std::shared_lock<std::shared_mutex> tracked_lock(tracked_textures_mutex_);
                const auto t = tracked_textures_.find(victim.id);
                victim.shrunk = t != tracked_textures_.end() && (t->second.host_floor != 0 || t->second.host_saved_bytes != 0 || t->second.recreate_submission != 0);
            }
            if (oldest->second.counted_resident) {
                address_texture_resident_bytes_ -= std::min(address_texture_resident_bytes_, oldest->second.budget_bytes);
            }
            note_address_texture_evicted(oldest->first);
            address_texture_keys_.erase(victim.id);
            address_textures_.erase(oldest);
            victims.push_back(victim);
            victim_ids.push_back(victim.id);
        }
        if (!over_count && victim_ids.empty()) address_texture_bytes_stuck_epoch_ = cur_frame;
        if (!victim_ids.empty()) {
            bridge_->unregister_resources(victim_ids);
            std::vector<uint32_t> cancel_ids;
            cancel_ids.reserve(victims.size());
            for (const Victim& victim : victims) {
                if (victim.pending && !victim.in_frame && !victim.recorded) cancel_ids.push_back(victim.id);
            }
            std::vector<uint8_t> cancelled_flags(cancel_ids.size(), 0u);
            if (!cancel_ids.empty()) cancel_deferred_creates(cancel_ids, cancelled_flags.data());
            size_t cancel_idx = 0u;
            std::vector<uint32_t> pool_evicted;
            std::vector<uint64_t> pool_evicted_bytes;
            for (const Victim& victim : victims) {
                if (victim.pending) {
                    const bool cancelled = (!victim.in_frame && !victim.recorded) && (cancelled_flags[cancel_idx++] != 0u);
                    untrack_guest_texture(victim.id, victim.entry.budget_bytes);
                    if (!cancelled) bridge_->destroy_or_defer_resource(victim.id, drop);
                    continue;
                }
                if (!victim.in_frame && !victim.recorded && victim.entry.budget_bytes != 0 && !victim.shrunk &&
                    texture_pool_for(victim.entry.budget_bytes)
                        .release(victim.entry.shape, victim.id, victim.entry.budget_bytes, &pool_evicted, &pool_evicted_bytes)) {
                    untrack_guest_texture(victim.id);
                    continue;
                }
                untrack_guest_texture(victim.id, victim.entry.budget_bytes);
                if (victim.entry.budget_bytes != 0) texture_budget().note_lru_evicted(victim.id, victim.entry.budget_bytes);
                bridge_->destroy_or_defer_resource(victim.id, drop);
            }
            if (!pool_evicted.empty()) {
                for (size_t i = 0; i < pool_evicted.size(); ++i) untrack_guest_texture(pool_evicted[i], pool_evicted_bytes[i]);
                bridge_->unregister_resources(pool_evicted);
                for (const uint32_t id : pool_evicted) bridge_->destroy_or_defer_resource(id, drop);
            }
        }
    }
    small_texture_pool().note_address_miss(evicted_address_keys_.erase(AddressTextureKeyHash{}(key)) != 0);

    // Backlog 38: reuse parked host textures of matching shape (zeroed before reuse); deferred skips pool.
    const uint32_t features = bridge_->options().features;
    const pso::WgpuTextureFormat create_format = storage_base_format(mapping.format, uav, 1u, features);
    const bool can_store = uav && storage_capable(create_format, features);
    const bool can_render_uav =
        uav && !can_store && dim == GpuTextureDimension::Dim2D && renderable_uav_fallback(create_format, features);
    SmallTextureShape shape{};
    shape.owner = reinterpret_cast<uintptr_t>(this); shape.dxgi_format = dxgi_format;
    shape.width = width; shape.height = safe_height; shape.depth = safe_depth;
    shape.mip_levels = safe_mips; shape.dim = static_cast<uint8_t>(dim); shape.storage = can_store;
    const uint32_t reused_id = (defer_this || can_render_uav) ? 0u : texture_pool_for(chain_bytes).acquire(shape, chain_bytes);
    const uint32_t id = reused_id != 0 ? reused_id : allocate_id();
    GpuCreateTexture2Payload payload{};
    payload.id = id; payload.width = width; payload.height = safe_height;
    payload.depth_or_layers = safe_depth; payload.mip_levels = safe_mips; payload.sample_count = 1;
    payload.dimension = static_cast<uint8_t>(dim);
    payload.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::CopyDst;
    if (can_store) payload.usage_flags |= GpuTextureUsage::StorageBinding;
    else if (can_render_uav) payload.usage_flags |= GpuTextureUsage::RenderAttachment | GpuTextureUsage::CopySrc;
    payload.format = static_cast<uint8_t>(create_format);
    if (const pso::WgpuTextureFormat sibling = pso::srgb_sibling(create_format);
        sibling != pso::WgpuTextureFormat::Undefined) {
        payload.view_format_count = 1; payload.view_formats[0] = static_cast<uint8_t>(sibling);
    }

    CommandEncoder enc;
    if (reused_id != 0 && gpu_texture_clear()) {
        GpuClearTexturePayload clear{}; clear.texture_id = id;
        enc.emit_packet(kGpuOpcodeClearTexture, &clear, sizeof(clear));
    } else if (reused_id != 0) {
        const std::vector<ZeroWrite> zeros =
            zero_fill_writes(width, safe_height, safe_depth, safe_mips, is3d_tex, effective_layout.block_width,
                             effective_layout.block_height, effective_layout.block_bytes);
        std::vector<uint8_t> zero_bytes;
        for (const ZeroWrite& z : zeros) {
            zero_bytes.assign(static_cast<size_t>(z.bytes), 0u);
            enc.write_texture(id, z.mip, 0, 0, 0, z.width, z.height, z.depth_or_layers, z.bytes_per_row,
                              z.rows_per_image, zero_bytes.data(), static_cast<uint32_t>(zero_bytes.size()));
        }
    } else if (defer_this) {
        enc.emit_packet(GpuOpcode::CreateTexture2, &payload, sizeof(payload));
        defer_create(id, enc);
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        enc.emit_packet(GpuOpcode::CreateTexture2, &payload, sizeof(payload));
        small_texture_pool().note_create(
            chain_bytes, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   std::chrono::steady_clock::now() - t0).count()));
    }
    // Queue victim destroys and new create/clear onto next_submission_ before bridge registration.
    if (defer_this) {
        if (drop.size() != 0) {
            std::lock_guard<std::mutex> queue(next_submission_mutex_);
            next_submission_.insert(next_submission_.end(), drop.data(), drop.data() + drop.size());
        }
    } else {
        std::lock_guard<std::mutex> queue(next_submission_mutex_);
        for (const CommandEncoder* e : {&drop, &enc}) {
            next_submission_.insert(next_submission_.end(), e->data(), e->data() + e->size());
        }
    }
    // Register with texture_budget() (resident = !defer_this) BEFORE note_created() and bridge publish.
    texture_budget().register_texture(id, chain_bytes, cur_frame, /*pinned=*/can_render_uav,
                                      /*evictable=*/!can_render_uav && !can_store, /*resident=*/!defer_this);
    if (reused_id == 0 && chain_bytes != 0) texture_budget().note_created(chain_bytes);

    bridge::TextureInfo info{};
    info.format = static_cast<pso::DxgiFormat>(dxgi_format); info.width = width; info.height = safe_height;
    info.depth_or_array_size = safe_depth; info.mip_levels = safe_mips; info.sample_count = 1;
    info.dimension = dim; info.gpu_va = gpu_va; info.layout = d3d12_layout; info.sampled_only = true;
    info.storage = (payload.usage_flags & GpuTextureUsage::StorageBinding) != 0;
    info.render_target = can_render_uav; info.created_format = create_format;
    bridge_->register_texture(id, info);

    if (gpu_va < kFakeGpuVaBase) {
        TrackedTexture tt{};
        tt.resource_id = id;
        tt.streamable = streamed_residency::address_texture_is_streamable(d3d12_layout, safe_mips, uav);
        tt.gpu_va = gpu_va; tt.dxgi_format = dxgi_format; tt.width = width; tt.height = safe_height;
        tt.depth = safe_depth; tt.mip_levels = safe_mips; tt.layout = d3d12_layout;
        tt.explicit_row_pitch = explicit_row_pitch;
        tt.dimension = dim == GpuTextureDimension::Dim1D ? ResourceDimension::Texture1D
                                                         : (dim == GpuTextureDimension::Dim3D ? ResourceDimension::Texture3D : ResourceDimension::Texture2D);
        tt.sample_count = 1;
        if (dim == GpuTextureDimension::Dim2D && safe_depth == 1u && safe_mips > 1u && shape_layout.known &&
            shape_layout.block_width > 1u && chain_bytes > kSmallTextureMaxBytes &&
            (payload.usage_flags & (GpuTextureUsage::RenderAttachment | GpuTextureUsage::StorageBinding)) == 0) {
            tt.has_create = true; tt.create = payload;
        }
        track_guest_texture(tt);
        const bool is3d = dim == GpuTextureDimension::Dim3D;
        uint64_t size = tiled_surface_bytes(d3d12_layout, dxgi_format, width, safe_height, is3d ? safe_depth : 1u,
                                            safe_mips, is3d ? 1u : safe_depth);
        if (size == 0) {
            const DxgiFormatLayout l = dxgi_format_layout(dxgi_format);
            size = l.known && l.block_width != 0 && l.block_height != 0
                       ? uint64_t{(width + l.block_width - 1u) / l.block_width} *
                             ((safe_height + l.block_height - 1u) / l.block_height) * l.block_bytes : 0u;
        }
        if (size != 0) register_view_texture_probe(cpu_address_for_gpu(gpu_va), size);
    }

    const bool count_resident = !defer_this && chain_bytes != 0u;
    if (count_resident) address_texture_resident_bytes_ += chain_bytes;
    address_textures_.emplace(key, AddressTextureEntry{id, ++address_texture_tick_, chain_bytes, shape, count_resident});
    address_texture_keys_[id] = key;
    return id;
}

namespace {
std::atomic<uint8_t> g_flush_mode{static_cast<uint8_t>(FlushMode::Index)};
std::atomic<uint32_t> g_crosscheck_every{1};
}  // namespace

void set_flush_mode(FlushMode mode) {
    g_flush_mode.store(static_cast<uint8_t>(mode), std::memory_order_relaxed);
}

FlushMode flush_mode() {
    return static_cast<FlushMode>(g_flush_mode.load(std::memory_order_relaxed));
}

void set_flush_crosscheck_every(uint32_t n) {
    g_crosscheck_every.store(n == 0 ? 1u : n, std::memory_order_relaxed);
}

void Device::flush_cpu_buffers(CommandEncoder& encoder, std::optional<os::WriteBatch>* submission_batch,
                               FlushChunkFn chunk_flush, void* chunk_flush_ctx) {
    os::lock_with_span(flush_mutex_, os::SpanKind::D3dLock);
    std::lock_guard<std::mutex> flush_lock(flush_mutex_, std::adopt_lock);
    auto maybe_flush_chunk = [&]() {
        if (chunk_flush != nullptr && encoder.size() >= (size_t{8} << 20)) chunk_flush(chunk_flush_ctx, encoder);
    };
    // Odd while a flush runs: bumped before any write mark is taken and again when it ends.
    flush_epoch_.fetch_add(1, std::memory_order_acq_rel);
    struct FlushEpochEnd {
        std::atomic<uint64_t>& epoch;
        ~FlushEpochEnd() { epoch.fetch_add(1, std::memory_order_acq_rel); }
    } flush_epoch_end{flush_epoch_};
    // G70 (#691): emit deferred DestroyResource packets from the previous frame once Present has
    // advanced (strictly after that frame's Present and before any draw in the new frame).
    bridge_->advance_present_frame(presents(), encoder);
    // #2419 / #663: once per Present, reclaim cold dedicated storage-relocation homes when live
    // dedicated bytes exceed the soft budget (zero-alloc O(1) no-op when under budget).
    const uint64_t cur_present = present_epoch();
    if (cur_present > storage_reclaim_last_present_) {
        storage_reclaim_last_present_ = cur_present;
        for (uint32_t pass = 0; pass < 4u && reclaim_cold_storage_homes(cur_present, encoder) != 0u; ++pass) {
            if (storage_dedicated_bytes_.load(std::memory_order_relaxed) <= reloc_policy::soft_max_bytes()) break;
        }
    }
    reupload_after_device_loss();  // before the marks are taken: this flush uploads what it resets
    // O36: one pass over the translated window's write marks for the buffers and the relocated
    // ranges below. A relocated range in the window whose slots are unmarked has not been written
    // since its bytes were last read (the same protocol as the buffers: marks taken before the
    // read), so it is not read and compared again.
    mark_pass_.begin();
    auto unwritten = [&](uint64_t cpu, uint64_t size) {
        flush_marked_.clear();
        return mark_pass_.take(cpu, static_cast<size_t>(size), &flush_marked_) && flush_marked_.empty();
    };
    // Native arena ranges (outside the translated window): the OS write tracking says whether any page was
    // written since this range's previous take. The take re-arms the tracking before the caller hashes,
    // so a write racing with the hash is seen next time. The first take (or one the platform cannot
    // answer) reports "possibly written" and only primes the cursor.
    auto native_unwritten = [&](os::WriteCursor& cursor, bool& primed, const void* host, uint64_t size) {
        flush_native_written_.clear();
        const bool ok = os::take_written_pages(host, size, &cursor, &flush_native_written_);
        const bool skip = ok && primed && flush_native_written_.empty();
        primed = ok;
        return skip;
    };
    // O36: take every dirty window slot once, then visit only the buffers and tracked textures
    // overlapping one (sharing this submission's MarkPass so a shared 64 KiB slot notifies both).
    flush_dirty_slots_.clear();
    const bool scanned = mark_pass_.take_dirty(&flush_dirty_slots_);
    // #1963: native flushes (no translated window) are driven by the OS write tracking. The host
    // ranges of the indexed buffers and relocated ranges (buffer_page_index_, uniform_page_index_,
    // storage_page_index_, ia_page_index_) are taken once here, with the flush's own cursor; only
    // the entries overlapping a written page are flushed / compared, plus every entry not primed yet
    // (new, re-keyed, or not covered by a successful take at its last visit) and every entry of a
    // range whose take could not tell.
    // Why that is enough: a primed entry was compared after the take of a flush covering it, so every
    // write since lands after that take and is reported by a later one, which flushes the entry.
    // Buffers the tracking does not cover (no take of their own succeeds) are flushed every time.
    const FlushMode mode = flush_mode();
    const bool verify_marks = os::guest_window::write_marks_verified();
    const bool indexed = !scanned && !verify_marks && mode != FlushMode::Full;
    const bool window_indexed = scanned && !verify_marks;
    const uint64_t seq = ++flush_seq_;
    const bool crosscheck = indexed && mode == FlushMode::CrossCheck &&
                            seq % g_crosscheck_every.load(std::memory_order_relaxed) == 0;
    // The indexed flushes' own cost (crosscheck flushes excluded), for A/B numbers in one run.
    struct IndexedTimer {
        bool on;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~IndexedTimer() {
            if (on) {
                count_work(Work::FlushIndexedCalls);
                count_work(Work::FlushIndexedNs, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                                         std::chrono::steady_clock::now() - t0)
                                                                         .count()));
            }
        }
    } indexed_timer{(indexed && !crosscheck) || window_indexed};
    if (indexed != page_index_live_) {
        // Entering or leaving the indexed mode: start over (every entry unprimed and re-indexed).
        {
            std::lock_guard<std::mutex> lock(tracked_mutex_);
            buffer_page_index_.clear();
            crosscheck_buffers_.clear();
            tracked_unprimed_.clear();
            for (Resource* r : tracked_) {
                if (r->flush_primed && r->flush_visit_seq + 1 < seq) {
                    // Skipped on the previous indexed flush(es): flush_cursor_ is their take end.
                    r->advance_write_cursor(flush_cursor_);
                }
                r->flush_indexed = false;
                r->flush_primed = false;
                tracked_unprimed_.insert(r);
            }
        }
        {
            std::lock_guard<std::mutex> lock(relocation_mutex_);
            uniform_page_index_.clear();
            crosscheck_uniforms_.clear();
            uniform_unprimed_.clear();
            for (auto& [key, r] : relocations_) {
                r.primed = false;
                uniform_unprimed_.insert(&r);
            }
        }
        {
            std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
            storage_page_index_.clear();
            crosscheck_storage_.clear();
            storage_unprimed_.clear();
            for (auto& [key, r] : storage_relocations_) {
                if (r.index_primed && r.visit_seq + 1 < seq) {
                    // Skipped on previous indexed flush(es): flush_cursor_ is its take end.
                    r.write_cursor = flush_cursor_;
                }
                r.index_primed = false;
                storage_unprimed_.insert(&r);
            }
        }
        {
            std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
            ia_page_index_.clear();
            crosscheck_ia_.clear();
            ia_unprimed_.clear();
            for (auto& [key, r] : ia_relocations_) {
                if (r.index_primed && r.visit_seq + 1 < seq) {
                    r.write_cursor = flush_cursor_;
                }
                r.index_primed = false;
                ia_unprimed_.insert(&r);
            }
        }
        page_index_live_ = indexed;
    }
    const uint64_t cur_alias_gen = alias_gen_.load(std::memory_order_acquire);
    if (window_indexed != window_index_live_ || (window_indexed && cur_alias_gen != window_index_alias_gen_)) {
        // Entering/leaving translated-window indexed mode or GPU->CPU alias table changed:
        // clear all slot indices and mark live entries unindexed so their current CPU addresses
        // are re-verified and re-indexed cleanly.
        {
            std::lock_guard<std::mutex> lock(tracked_mutex_);
            tracked_slot_tracker_.reset_all([&](auto add) {
                for (Resource* r : tracked_) {
                    r->set_slot_indexed(false);
                    add(r);
                }
            });
        }
        {
            std::lock_guard<std::mutex> lock(relocation_mutex_);
            uniform_slot_tracker_.reset_all([&](auto add) {
                for (auto& [key, r] : relocations_) {
                    add(&r);
                }
            });
        }
        {
            std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
            storage_slot_tracker_.reset_all([&](auto add) {
                for (auto& [key, r] : storage_relocations_) {
                    add(&r);
                }
            });
        }
        {
            std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
            ia_slot_tracker_.reset_all([&](auto add) {
                for (auto& [key, r] : ia_relocations_) {
                    add(&r);
                }
            });
        }
        window_index_live_ = window_indexed;
        window_index_alias_gen_ = cur_alias_gen;
    }
    // The ranges taken are the indexed buffers' and relocated ranges' (merged, page-aligned).
    flush_take_ranges_.clear();
    flush_taken_ok_.clear();
    flush_taken_failed_.clear();
    flush_dirty_pages_.clear();
    if (indexed) {
        std::lock_guard<std::mutex> lock(tracked_mutex_);
        const auto& h = buffer_page_index_.hulls();
        flush_take_ranges_.assign(h.begin(), h.end());
    }
    if (indexed) {
        // The relocated uniform ranges are taken too (also where no buffer covers them), so only the
        // ones overlapping a written page are compared.
        std::lock_guard<std::mutex> lock(relocation_mutex_);
        const auto& h = uniform_page_index_.hulls();
        flush_take_ranges_.insert(flush_take_ranges_.end(), h.begin(), h.end());
    }
    if (indexed) {
        // And the relocated storage ranges, so only the ones overlapping a written page are hashed.
        std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
        const auto& h = storage_page_index_.hulls();
        flush_take_ranges_.insert(flush_take_ranges_.end(), h.begin(), h.end());
    }
    if (indexed) {
        // And the relocated IA (vertex / index) ranges.
        std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
        const auto& h = ia_page_index_.hulls();
        flush_take_ranges_.insert(flush_take_ranges_.end(), h.begin(), h.end());
        merge_ranges(&flush_take_ranges_);
    }
    const auto buffers_t0 = std::chrono::steady_clock::now();
    // The OS write bits of the buffers and of the relocated storage / index ranges, collected in one pass
    // that outlives the loops below (each take inside the ranges then skips its own GetWriteWatch).
    flush_host_ranges_.clear();
    std::optional<os::WriteBatch> local_batch;
    std::optional<os::WriteBatch>& write_batch = submission_batch != nullptr ? *submission_batch : local_batch;
    // #663: the watched ranges of the tracked textures are collected with the buffers when the batch
    // outlives the flush: the append phase's bound-texture takes then read the stamps (one
    // GetWriteWatch per merged range and submission instead of one per bound texture).
    flush_texture_hulls_.clear();
    if (indexed && submission_batch != nullptr) {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        const auto& h = texture_watch_index_.hulls();
        flush_texture_hulls_.assign(h.begin(), h.end());
    }
    // Save `flush_from` (the previous flush's take end) so any primed buffer / storage / IA entry
    // skipped on prior indexed flushes can lazily advance its own write cursor to `flush_from`.
    const os::WriteCursor flush_from = flush_cursor_;
    {
        std::lock_guard<std::mutex> lock(tracked_mutex_);
        // Verification mode compares unmarked pages too, so it visits everything.
        if (!window_indexed) {
            // Native: every tracked buffer takes its written pages below. Collect the OS write bits
            // of all of them in one pass first, so each buffer does not pay a GetWriteWatch call.
            // (Indexed entries lie inside flush_take_ranges_.)
            flush_host_ranges_.reserve(flush_take_ranges_.size() + (indexed ? tracked_unprimed_.size() + 64u : tracked_.size()));
            flush_host_ranges_.insert(flush_host_ranges_.end(), flush_take_ranges_.begin(), flush_take_ranges_.end());
            flush_host_ranges_.insert(flush_host_ranges_.end(), flush_texture_hulls_.begin(), flush_texture_hulls_.end());
            const auto add_buffer_range = [&](const Resource* r) {
                if (r->cpu_address() == 0 || r->shadow_bytes() == 0) {
                    return;
                }
                if (const auto* live = static_cast<const uint8_t*>(
                        com::guest_to_host(r->cpu_address(), static_cast<size_t>(r->shadow_bytes())))) {
                    flush_host_ranges_.emplace_back(reinterpret_cast<uintptr_t>(live),
                                                    reinterpret_cast<uintptr_t>(live) + static_cast<uintptr_t>(r->shadow_bytes()));
                }
            };
            if (indexed) {
                // Every non-indexed buffer has flush_primed == false and is in tracked_unprimed_.
                for (const Resource* r : tracked_unprimed_) {
                    if (!r->flush_indexed) {
                        add_buffer_range(r);
                    }
                }
            } else {
                for (const Resource* r : tracked_) {
                    add_buffer_range(r);
                }
            }
            const auto add_range = [&](uint64_t cpu, uint64_t size) {
                if (const auto* live = static_cast<const uint8_t*>(com::guest_to_host(cpu, static_cast<size_t>(size)))) {
                    flush_host_ranges_.emplace_back(reinterpret_cast<uintptr_t>(live),
                                                    reinterpret_cast<uintptr_t>(live) + static_cast<uintptr_t>(size));
                }
            };
            {
                std::lock_guard<std::mutex> rlock(storage_relocation_mutex_);
                if (indexed) {
                    // Every entry outside storage_page_index_ has index_primed == false (in storage_unprimed_).
                    for (const RelocatedStorage* r : storage_unprimed_) {
                        if (!storage_page_index_.contains(r)) {
                            add_range(cpu_address_for_gpu(r->va), r->size);
                        }
                    }
                } else {
                    for (const auto& [key, r] : storage_relocations_) {
                        add_range(cpu_address_for_gpu(r.va), r.size);
                    }
                }
            }
            {
                std::lock_guard<std::mutex> rlock(ia_relocation_mutex_);
                if (indexed) {
                    // Every entry outside ia_page_index_ has index_primed == false (in ia_unprimed_).
                    for (const RelocatedIa* r : ia_unprimed_) {
                        if (!ia_page_index_.contains(r)) {
                            add_range(cpu_address_for_gpu(r->va), r->size);
                        }
                    }
                } else {
                    for (const auto& [key, r] : ia_relocations_) {
                        add_range(cpu_address_for_gpu(r.va), r.size);
                    }
                }
            }
            {
                uint64_t calls0 = 0, bytes0 = 0, calls1 = 0, bytes1 = 0;
                os::thread_write_watch_stats(&calls0, &bytes0);
                const auto collect_t0 = std::chrono::steady_clock::now();
                write_batch.emplace(&flush_host_ranges_);
                count_work(Work::FlushPrecollectNs,
                           static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                     std::chrono::steady_clock::now() - collect_t0)
                                                     .count()));
                os::thread_write_watch_stats(&calls1, &bytes1);
                count_work(Work::FlushPrecollectCalls, calls1 - calls0);
                count_work(Work::FlushPrecollectBytes, bytes1 - bytes0);
                uint64_t parked = 0, faults = 0, unparks = 0;
                os::cold_parking_stats(&parked, &faults, &unparks);
                count_work(Work::FlushColdParkedBytes, parked);
                count_work(Work::FlushColdFaults, faults - cold_faults_seen_);
                count_work(Work::FlushColdUnparks, unparks - cold_unparks_seen_);
                cold_faults_seen_ = faults;
                cold_unparks_seen_ = unparks;
            }
            if (indexed) {
                // One take over all ranges from the flush cursor (os::take_written_pages_ranges).
                flush_take_ok_flags_.clear();
                os::take_written_pages_ranges(flush_take_ranges_, &flush_cursor_, &flush_dirty_pages_,
                                              &flush_take_ok_flags_);
                for (size_t i = 0; i < flush_take_ranges_.size(); ++i) {
                    (flush_take_ok_flags_[i] != 0 ? flush_taken_ok_ : flush_taken_failed_)
                        .push_back(flush_take_ranges_[i]);
                }
                std::sort(flush_dirty_pages_.begin(), flush_dirty_pages_.end());
                flush_dirty_pages_.erase(std::unique(flush_dirty_pages_.begin(), flush_dirty_pages_.end()),
                                         flush_dirty_pages_.end());
                count_work(Work::FlushIndexTakes, flush_take_ranges_.size());
                count_work(Work::FlushIndexTakeFailures, flush_taken_failed_.size());
                count_work(Work::FlushIndexDirtyPages, flush_dirty_pages_.size());

                // The buffers the takes name (primed ones; the unprimed ones are visited below too).
                flush_visit_keys_.clear();
                buffer_page_index_.collect_pages(flush_dirty_pages_, os::kWrittenPageSize, &flush_visit_keys_);
                for (const auto& h : flush_taken_failed_) {
                    buffer_page_index_.collect_range(h.first, h.second, &flush_visit_keys_);
                }
                for (const void* key : flush_visit_keys_) {
                    Resource* r = const_cast<Resource*>(static_cast<const Resource*>(key));
                    if (r->flush_primed && r->flush_visit_seq != seq && r->flush_visit_seq + 1 < seq) {
                        // Skipped on the previous indexed flush(es): no page of it was written before
                        // `flush_from`, so its own take in flush_shadow may start at `flush_from`.
                        r->advance_write_cursor(flush_from);
                    }
                    r->flush_visit_seq = seq;
                }
                // --flush-crosscheck: an entry skipped last time although it changed must be named now.
                for (const void* key : crosscheck_buffers_) {
                    const Resource* r = static_cast<const Resource*>(key);
                    if (r->flush_visit_seq == seq || !r->flush_primed) {
                        count_work(Work::FlushCrosscheckLate);
                    } else {
                        count_work(Work::FlushCrosscheckMisses);
                        std::fprintf(stderr, "[flush-crosscheck] buffer %u (guest 0x%llx, %llu bytes) changed unreported\n",
                                     r->id(), static_cast<unsigned long long>(r->cpu_address()),
                                     static_cast<unsigned long long>(r->shadow_bytes()));
                    }
                }
                crosscheck_buffers_.clear();
                uint64_t visited = 0, skipped = 0, untracked = 0;
                auto visit_buffer = [&](Resource* r) {
                    if (r->cpu_address() == 0 || r->shadow_bytes() == 0) {
                        return;
                    }
                    const bool skip = r->flush_primed && r->flush_visit_seq != seq;
                    if (skip && !crosscheck) {
                        ++skipped;
                        return;
                    }
                    if (r->flush_primed && r->flush_visit_seq != seq && r->flush_visit_seq + 1 < seq) {
                        // Skipped on the previous indexed flush(es) and visited now only for crosscheck.
                        r->advance_write_cursor(flush_from);
                    }
                    r->set_slot_indexed(false);
                    const uint64_t uploaded = r->flush_shadow(encoder, &mark_pass_);
                    r->flush_visit_seq = seq;
                    ++visited;
                    if (skip) {
                        ++skipped;
                        if (uploaded != 0) {
                            crosscheck_buffers_.insert(r);
                        }
                    }
                    uintptr_t lo = 0, hi = 0;
                    if (r->write_tracked_host_range(&lo, &hi)) {
                        buffer_page_index_.add(r, lo, hi);
                        r->flush_indexed = true;
                        r->flush_primed = ranges_cover(flush_taken_ok_, lo, hi);
                    } else {
                        buffer_page_index_.remove(r);
                        r->flush_indexed = false;
                        r->flush_primed = false;
                        ++untracked;
                    }
                    if (r->flush_primed) {
                        tracked_unprimed_.erase(r);
                    } else {
                        tracked_unprimed_.insert(r);
                    }
                };
                if (!crosscheck) {
                    // Only the buffers a take reported (flush_visit_seq == seq) and the unprimed ones
                    // need visiting: O(dirty + unprimed) instead of O(tracked_).
                    flush_buffer_candidates_.clear();
                    flush_buffer_candidates_.reserve(flush_visit_keys_.size() + tracked_unprimed_.size());
                    for (const void* key : flush_visit_keys_) {
                        flush_buffer_candidates_.push_back(const_cast<Resource*>(static_cast<const Resource*>(key)));
                    }
                    flush_buffer_candidates_.insert(flush_buffer_candidates_.end(), tracked_unprimed_.begin(),
                                                    tracked_unprimed_.end());
                    std::sort(flush_buffer_candidates_.begin(), flush_buffer_candidates_.end(),
                              [](const Resource* a, const Resource* b) {
                                  return a->id() != b->id() ? a->id() < b->id() : a < b;
                              });
                    flush_buffer_candidates_.erase(
                        std::unique(flush_buffer_candidates_.begin(), flush_buffer_candidates_.end()),
                        flush_buffer_candidates_.end());
                    for (Resource* r : flush_buffer_candidates_) {
                        visit_buffer(r);
                    }
                    skipped += static_cast<uint64_t>(tracked_.size() - flush_buffer_candidates_.size());
                } else {
                    for (Resource* r : tracked_) {
                        visit_buffer(r);
                    }
                }
                count_work(Work::FlushBuffersVisited, visited);
                count_work(Work::FlushBuffersSkipped, skipped);
                count_work(Work::FlushBuffersUntracked, untracked);
            } else {
                for (Resource* r : tracked_) {
                    r->set_slot_indexed(false);
                    r->flush_shadow(encoder, &mark_pass_);
                }
            }
        } else {
            // O36 / #2154: translated-window indexed flush visits only buffers overlapping a dirty
            // 64 KiB slot plus unindexed buffers: O(dirty + unindexed) instead of O(tracked_).
            tracked_slot_tracker_.collect_candidates(
                flush_dirty_slots_, &flush_visit_keys_, &flush_buffer_candidates_,
                [](const Resource* a, const Resource* b) {
                    return a->id() != b->id() ? a->id() < b->id() : a < b;
                });
            uint64_t visited = 0;
            for (Resource* r : flush_buffer_candidates_) {
                r->flush_shadow(encoder, &mark_pass_);
                ++visited;
                if (r->window_marks_in_use()) {
                    r->set_slot_indexed(tracked_slot_tracker_.index(r, r->cpu_address(), r->shadow_bytes()));
                } else {
                    tracked_slot_tracker_.mark_unindexed(r);
                    r->set_slot_indexed(false);
                }
            }
            const uint64_t skipped = static_cast<uint64_t>(tracked_.size() - flush_buffer_candidates_.size());
            count_work(Work::FlushBuffersVisited, visited);
            count_work(Work::FlushBuffersSkipped, skipped);
        }
    }
    if ((indexed && !crosscheck) || window_indexed) {
        count_work(Work::FlushBufferNs, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                                std::chrono::steady_clock::now() - buffers_t0)
                                                                .count()));
    }
    maybe_flush_chunk();
    // G68 / R14 Fix 3 (#663, #2419): propagate the same submission MarkPass's exact dirty 64 KiB
    // slots to tracked window textures so textures sharing a slot with buffers never lose marks
    // and only re-hash bands overlapping those exact dirty slots.
    {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        if (!scanned) {
            if (texture_slot_index_.size() != 0) {
                texture_slot_index_.clear();
                for (auto& [id, tex] : tracked_textures_) {
                    tex.window_indexed = false;
                    tex.window_checked = false;
                    tex.streaming_full_frames = 0;
                    tex.dirty_slots.mark_all();
                    tex.slot_hashes.clear();
                }
                bump_texture_sync_generation();
            } else if (!window_indexed && !tracked_textures_.empty()) {
                bump_texture_sync_generation();
            }
        } else if (!flush_dirty_slots_.empty() && texture_slot_index_.size() != 0) {
            if (!std::is_sorted(flush_dirty_slots_.begin(), flush_dirty_slots_.end())) {
                std::sort(flush_dirty_slots_.begin(), flush_dirty_slots_.end());
            }
            flush_visit_keys_.clear();
            texture_slot_index_.collect(flush_dirty_slots_, &flush_visit_keys_);
            for (const void* key : flush_visit_keys_) {
                const uint32_t tex_id = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(key));
                if (auto it = tracked_textures_.find(tex_id); it != tracked_textures_.end()) {
                    TrackedTexture& tex = it->second;
                    if (tex.window_indexed && tex.window_indexed_size != 0) {
                        texture_dirty_slots::record_sorted_dirty_slots(
                            tex.dirty_slots, tex.window_indexed_va, tex.window_indexed_size,
                            flush_dirty_slots_.data(), flush_dirty_slots_.size());
                    } else {
                        tex.dirty_slots.mark_all();
                    }
                }
            }
            if (!flush_visit_keys_.empty()) bump_texture_sync_generation();
        } else if (!window_indexed && !tracked_textures_.empty()) {
            bump_texture_sync_generation();
        }
    }
    // Relocated uniform ranges: refresh the aligned copies whose guest bytes changed.
    const auto uniforms_t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(relocation_mutex_);
        flush_visit_keys_.clear();
        if (indexed) {
            uniform_page_index_.collect_pages(flush_dirty_pages_, os::kWrittenPageSize, &flush_visit_keys_);
            for (const auto& h : flush_taken_failed_) {
                uniform_page_index_.collect_range(h.first, h.second, &flush_visit_keys_);
            }
            for (const void* key : flush_visit_keys_) {
                const_cast<RelocatedUniform*>(static_cast<const RelocatedUniform*>(key))->visit_seq = seq;
            }
            for (const void* key : crosscheck_uniforms_) {
                const RelocatedUniform* r = static_cast<const RelocatedUniform*>(key);
                if (r->visit_seq == seq || !r->primed) {
                    count_work(Work::FlushCrosscheckLate);
                } else {
                    count_work(Work::FlushCrosscheckMisses);
                    std::fprintf(stderr, "[flush-crosscheck] uniform range 0x%llx (%llu bytes) changed unreported\n",
                                 static_cast<unsigned long long>(r->va), static_cast<unsigned long long>(r->size));
                }
            }
            crosscheck_uniforms_.clear();
        }
        uint64_t compared = 0, skipped = 0;
        auto visit_uniform = [&](RelocatedUniform& r) {
            // (Covered again this time: the buffer around it may have left the index since.)
            uintptr_t u_lo = 0, u_hi = 0;
            const bool skip = indexed && r.primed && r.visit_seq != seq && uniform_page_index_.range_of(&r, &u_lo, &u_hi) &&
                              ranges_cover(flush_taken_ok_, u_lo, u_hi);
            if (skip && !crosscheck) {
                ++skipped;
                return;
            }
            if (crosscheck && !skip && r.primed && r.visit_seq != seq) {
                // The indexed flush below visits only the reported and the unprimed entries: this one
                // needed a comparison although it is neither.
                count_work(Work::FlushCrosscheckMisses);
                std::fprintf(stderr, "[flush-crosscheck] uniform range 0x%llx (%llu bytes) not a flush candidate\n",
                             static_cast<unsigned long long>(r.va), static_cast<unsigned long long>(r.size));
            }
            const uint64_t cpu = cpu_address_for_gpu(r.va);
            if (!indexed && unwritten(cpu, r.size) && !r.shadow.empty()) {
                if (window_indexed) {
                    ++skipped;
                    uniform_slot_tracker_.index(&r, cpu, r.size);
                }
                return;
            }
            ++compared;
            if (skip) {
                ++skipped;
            }
            // R40: compare the live bytes in place where they are mapped in one piece (no copy
            // through the arena's checked read for an unchanged range, the usual case).
            // (The view holds the arena lock: another guest thread must not decommit the pages mid-read.)
            bool unchanged = false;
            bool have_bytes = false;
            bool changed = false;
            bool emitted_diff = false;
            uintptr_t host = 0;
            thread_local std::vector<upload_diff::DirtySpan> uniform_spans;
            const auto emit_uniform_diff = [&](const uint8_t* live_bytes) {
                if (r.shadow.size() == r.size && r.size > 256u) {
                    uniform_spans.clear();
                    upload_diff::append_dirty_spans(0u, r.shadow.data(), live_bytes, static_cast<size_t>(r.size),
                                                    r.size, upload_diff::kDefaultGapMergeBytes, &uniform_spans);
                    uint64_t uploaded = 0;
                    for (const upload_diff::DirtySpan& sp : uniform_spans) {
                        std::memcpy(r.shadow.data() + sp.offset, live_bytes + sp.offset,
                                    static_cast<size_t>(sp.length));
                        encoder.write_buffer_merging(r.buffer_id, static_cast<uint32_t>(r.offset + sp.offset),
                                                     r.shadow.data() + sp.offset, static_cast<uint32_t>(sp.length));
                        uploaded += sp.length;
                    }
                    if (uploaded != 0) {
                        note_upload(uploaded);
                    }
                    changed = uploaded != 0;
                    emitted_diff = true;
                    return;
                }
                const os::HostAllocTagScope alloc_tag(os::HostAllocTag::GuestShadow);
                r.shadow.assign(live_bytes, live_bytes + r.size);
                changed = true;
            };
            {
                const com::GuestRangeView view(cpu, static_cast<size_t>(r.size));
                if (view.data() != nullptr) {
                    host = reinterpret_cast<uintptr_t>(view.data());
                    if (r.shadow.size() == r.size && same_bytes(view.data(), r.shadow.data(), r.shadow.size())) {
                        unchanged = true;
                    } else {
                        // Update shadow directly from the live view while holding the arena lock,
                        // avoiding an intermediate scratch copy and redundant vector compare.
                        emit_uniform_diff(view.data());
                        have_bytes = true;
                    }
                }
            }
            if (!unchanged && !have_bytes) {
                flush_bytes_scratch_.resize(static_cast<size_t>(r.size));
                if (com::read_guest(cpu, flush_bytes_scratch_.data(), flush_bytes_scratch_.size()) &&
                    (r.shadow.size() != r.size || !same_bytes(flush_bytes_scratch_.data(), r.shadow.data(), r.shadow.size()))) {
                    emit_uniform_diff(flush_bytes_scratch_.data());
                }
            }
            if (changed && !emitted_diff) {
                encoder.write_buffer_merging(r.buffer_id, static_cast<uint32_t>(r.offset), r.shadow.data(),
                                             static_cast<uint32_t>(r.size));
                note_upload(r.size);
            }
            if (window_indexed) {
                if (!r.shadow.empty() && os::guest_window::translated(cpu)) {
                    uniform_slot_tracker_.index(&r, cpu, r.size);
                } else {
                    uniform_slot_tracker_.mark_unindexed(&r);
                }
                return;
            }
            if (!indexed) {
                return;
            }
            if (skip && changed) {
                crosscheck_uniforms_.insert(&r);
            }
            // Indexed by its host range once it has been compared in place (a range read only through
            // the checked copy, or never written, is compared every time).
            if (host != 0 && !r.shadow.empty()) {
                const uintptr_t hi = host + static_cast<uintptr_t>(r.size);
                uniform_page_index_.add(&r, host, hi);
                r.primed = ranges_cover(flush_taken_ok_, host, hi);
            } else {
                uniform_page_index_.remove(&r);
                r.primed = false;
            }
            if (r.primed) {
                uniform_unprimed_.erase(&r);
            } else {
                uniform_unprimed_.insert(&r);
            }
        };
        // Deterministic home order (buffer_id, offset) so contiguous uniform slots coalesce via
        // write_buffer_merging; each entry owns a disjoint home so upload order does not affect results.
        const auto by_home = [](const RelocatedUniform* a, const RelocatedUniform* b) {
            if (a->buffer_id != b->buffer_id) return a->buffer_id < b->buffer_id;
            if (a->offset != b->offset) return a->offset < b->offset;
            return a->va != b->va ? a->va < b->va : a < b;
        };
        if (indexed && !crosscheck) {
            // Only the entries a take reported (visit_seq == seq) and the unprimed ones can need a
            // comparison: a primed entry is indexed, so its range lies in a take range that either
            // succeeded (and named none of its pages) or failed (collect_range above visited it).
            // Visiting just those makes this loop O(reported) instead of O(relocations_); the
            // --flush-crosscheck flushes walk every entry and count a needed one that is neither.
            flush_uniform_candidates_.clear();
            flush_uniform_candidates_.reserve(flush_visit_keys_.size() + uniform_unprimed_.size());
            for (const void* key : flush_visit_keys_) {
                flush_uniform_candidates_.push_back(const_cast<RelocatedUniform*>(static_cast<const RelocatedUniform*>(key)));
            }
            flush_uniform_candidates_.insert(flush_uniform_candidates_.end(), uniform_unprimed_.begin(), uniform_unprimed_.end());
            std::sort(flush_uniform_candidates_.begin(), flush_uniform_candidates_.end(), by_home);
            flush_uniform_candidates_.erase(
                std::unique(flush_uniform_candidates_.begin(), flush_uniform_candidates_.end()),
                flush_uniform_candidates_.end());
            skipped += static_cast<uint64_t>(relocations_.size() - flush_uniform_candidates_.size());
        } else if (window_indexed) {
            uniform_slot_tracker_.collect_candidates(flush_dirty_slots_, &flush_visit_keys_,
                                                     &flush_uniform_candidates_, by_home);
            skipped += static_cast<uint64_t>(relocations_.size() - flush_uniform_candidates_.size());
        } else {
            flush_uniform_candidates_.clear();
            flush_uniform_candidates_.reserve(relocations_.size());
            for (auto& [key, r] : relocations_) {
                flush_uniform_candidates_.push_back(&r);
            }
            std::sort(flush_uniform_candidates_.begin(), flush_uniform_candidates_.end(), by_home);
        }
        for (RelocatedUniform* r : flush_uniform_candidates_) {
            visit_uniform(*r);
        }
        encoder.break_merge();
        if (indexed || window_indexed) {
            count_work(Work::FlushUniformsCompared, compared);
            count_work(Work::FlushUniformsSkipped, skipped);
        }
    }
    if ((indexed && !crosscheck) || window_indexed) {
        count_work(Work::FlushUniformNs, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                                 std::chrono::steady_clock::now() - uniforms_t0)
                                                                 .count()));
    }
    maybe_flush_chunk();
    // Relocated storage buffers (G51): refresh any relocated range whose guest bytes changed.
    {
        std::unique_lock<std::mutex> lock(storage_relocation_mutex_);
        flush_visit_keys_.clear();
        flush_storage_job_count_ = 0;
        // Indexed flushes (native page-indexed or translated-window slot-indexed) hash the ranges
        // that may have changed without the lock (StorageHashJob).
        const bool defer_hashes = (indexed && !crosscheck) || window_indexed;
        if (indexed) {
            // As the uniform ranges above: the entries a take reported (or whose take failed) are
            // visited; a primed entry no take named is unchanged since its last comparison.
            storage_page_index_.collect_pages(flush_dirty_pages_, os::kWrittenPageSize, &flush_visit_keys_);
            for (const auto& h : flush_taken_failed_) {
                storage_page_index_.collect_range(h.first, h.second, &flush_visit_keys_);
            }
            for (const void* key : flush_visit_keys_) {
                RelocatedStorage* r = const_cast<RelocatedStorage*>(static_cast<const RelocatedStorage*>(key));
                if (r->index_primed && r->visit_seq != seq && r->visit_seq + 1 < seq) {
                    // Skipped on previous indexed flush(es): no page of it was written before
                    // `flush_from`, so its own take may start at `flush_from`.
                    r->write_cursor = flush_from;
                }
                r->visit_seq = seq;
            }
            for (const void* key : crosscheck_storage_) {
                const RelocatedStorage* r = static_cast<const RelocatedStorage*>(key);
                if (r->visit_seq == seq || !r->index_primed) {
                    count_work(Work::FlushCrosscheckLate);
                } else {
                    count_work(Work::FlushCrosscheckMisses);
                    std::fprintf(stderr, "[flush-crosscheck] storage range 0x%llx (%llu bytes) changed unreported\n",
                                 static_cast<unsigned long long>(r->va), static_cast<unsigned long long>(r->size));
                }
            }
            crosscheck_storage_.clear();
        }
        uint64_t storage_compared = 0, storage_skipped = 0;
        // Indexed flushes: (re-)index the range at the host address it was looked at (primed when this
        // flush's take covered it), or drop it from the index when it is not mapped in one piece.
        const auto reindex_storage = [&](RelocatedStorage& r, uintptr_t seen_host, bool index_skip, bool uploaded) {
            if (!indexed) {
                return;
            }
            if (index_skip && uploaded) {
                crosscheck_storage_.insert(&r);
            }
            if (seen_host != 0) {
                const uintptr_t hi = seen_host + static_cast<uintptr_t>(r.size);
                storage_page_index_.add(&r, seen_host, hi);
                r.index_primed = r.ever_uploaded && ranges_cover(flush_taken_ok_, seen_host, hi);
            } else {
                storage_page_index_.remove(&r);
                r.index_primed = false;
            }
            if (r.index_primed) {
                storage_unprimed_.erase(&r);
            } else {
                storage_unprimed_.insert(&r);
            }
        };
        // The write tracking take and the hash both run without the lock (StorageHashJob): the take is
        // made on a copy of the entry's cursor, committed back only if the entry is still this one when
        // the jobs are applied.
        const auto enqueue_storage_job = [&](RelocatedStorage& r, uint64_t cpu, bool marks_vouch) {
            if (flush_storage_job_count_ == flush_storage_jobs_.size()) {
                flush_storage_jobs_.emplace_back();
            }
            StorageHashJob& job = flush_storage_jobs_[flush_storage_job_count_++];
            job.entry = &r;
            job.va = r.va;
            job.size = r.size;
            job.dedicated = r.dedicated;
            job.created_epoch = r.created_epoch;
            job.cpu = cpu;
            job.write_cursor = r.write_cursor;
            job.write_primed = r.write_primed;
            job.marks_vouch = marks_vouch;
            job.ever_uploaded = r.ever_uploaded;
            job.last_hash = r.last_hash;
            job.prev_blocks.swap(r.block_hashes);  // given back when the job is applied (large ranges)
            job.tracked_written = false;
            job.buffer_id = r.buffer_id;
            job.offset = r.offset;
            job.packets_begin = job.packets_end = 0;
            job.upload = false;
        };
        auto visit_storage = [&](RelocatedStorage& r) {
            bool index_skip = false;
            if (indexed && r.index_primed && r.ever_uploaded && r.visit_seq != seq) {
                uintptr_t lo = 0, hi = 0;
                index_skip = storage_page_index_.range_of(&r, &lo, &hi) && ranges_cover(flush_taken_ok_, lo, hi);
            }
            if (indexed) {
                ++(index_skip ? storage_skipped : storage_compared);
            }
            if (index_skip && !crosscheck) {
                return;
            }
            if (indexed && r.index_primed && r.visit_seq != seq && r.visit_seq + 1 < seq) {
                // Skipped on previous indexed flush(es) and visited now only for crosscheck.
                r.write_cursor = flush_from;
            }
            r.visit_seq = seq;
            uintptr_t seen_host = 0;
            bool uploaded = false;
            const auto reindex = [&]() { reindex_storage(r, seen_host, index_skip, uploaded); };
            const uint64_t cpu = cpu_address_for_gpu(r.va);
            const bool marks_vouch = r.ever_uploaded && !r.hash_next_flush;  // hashed below otherwise
            r.hash_next_flush = false;
            if (unwritten(cpu, r.size) && marks_vouch) {
                if (window_indexed) {
                    ++storage_skipped;
                    storage_slot_tracker_.index(&r, cpu, r.size);
                } else {
                    reindex();
                }
                return;
            }
            if (window_indexed) {
                ++storage_compared;
                enqueue_storage_job(r, cpu, marks_vouch);
                return;
            }
            if (defer_hashes) {
                enqueue_storage_job(r, cpu, marks_vouch);
                return;
            }
            // R40: hash the live bytes in place where they are mapped in one piece and copy them
            // only when they changed (most ranges are unchanged at most submissions).
            storage_block_diff::HashResult hres{};
            std::vector<uint64_t> cur_blocks;
            const std::vector<uint64_t>* prev_blocks = r.ever_uploaded ? &r.block_hashes : nullptr;
            bool mapped = false;
            bool unchanged = false;
            const bool gpu_pt = os::xmem_windows::has_gpu_page_mappings_in_range(r.va, r.size);
            if (!gpu_pt) {
                const com::GuestRangeView view(cpu, static_cast<size_t>(r.size));  // holds the arena lock
                if (view.data() != nullptr) {
                    mapped = true;
                    seen_host = reinterpret_cast<uintptr_t>(view.data());
                    if (native_unwritten(r.write_cursor, r.write_primed, view.data(), r.size) && marks_vouch) {
                        unchanged = true;  // no page written since the last hash: same bytes
                    } else {
                        hres = storage_block_diff::hash_blocks_and_root(
                            view.data(), r.size, prev_blocks, r.last_hash, r.ever_uploaded, nullptr, &cur_blocks);
                        if (!hres.changed) {
                            unchanged = true;
                        } else {
                            flush_bytes_scratch_.assign(view.data(), view.data() + r.size);
                        }
                    }
                }
            }
            if (unchanged) {
                reindex();
                return;
            }
            if (!mapped) {
                if (!gpu_pt && !guest_byte_readable(cpu)) {
                    reindex();
                    return;
                }
                flush_bytes_scratch_.resize(static_cast<size_t>(r.size));
                if (!(gpu_pt ? streamed_residency::read_gpu_window_best_effort(
                                   r.va, cpu, flush_bytes_scratch_.data(), flush_bytes_scratch_.size())
                             : read_guest_best_effort(cpu, flush_bytes_scratch_.data(), flush_bytes_scratch_.size()))) {
                    reindex();
                    return;
                }
                hres = storage_block_diff::hash_blocks_and_root(
                    flush_bytes_scratch_.data(), r.size, prev_blocks, r.last_hash, r.ever_uploaded, nullptr, &cur_blocks);
                if (!hres.changed) {
                    reindex();
                    return;
                }
            }
            if (!r.ever_uploaded) {
                r.block_hashes.clear();
            }
            const uint64_t uploaded_bytes = storage_block_diff::encode_changed(
                encoder, r.buffer_id, r.offset, flush_bytes_scratch_.data(), r.size, r.block_hashes, cur_blocks,
                kMaxWriteChunk);
            if (uploaded_bytes != 0) {
                count_work(Work::BufferUploads);
                note_upload(uploaded_bytes);
                reloc_home_stats::global().note_dirty_upload(uploaded_bytes);
            }
            r.last_hash = hres.root_hash;
            r.block_hashes.swap(cur_blocks);
            r.ever_uploaded = true;
            uploaded = uploaded_bytes != 0;
            reindex();
        };
        if ((indexed && !crosscheck) || window_indexed) {
            if (indexed) {
                // Only the entries a take reported (visit_seq == seq) and the unprimed ones can need a
                // comparison (as the uniform ranges): O(reported) instead of O(storage_relocations_).
                flush_storage_candidates_.clear();
                flush_storage_candidates_.reserve(flush_visit_keys_.size() + storage_unprimed_.size());
                for (const void* key : flush_visit_keys_) {
                    flush_storage_candidates_.push_back(const_cast<RelocatedStorage*>(static_cast<const RelocatedStorage*>(key)));
                }
                flush_storage_candidates_.insert(flush_storage_candidates_.end(), storage_unprimed_.begin(), storage_unprimed_.end());
                // Deterministic order (guest VA, then size); each entry has its own home.
                std::sort(flush_storage_candidates_.begin(), flush_storage_candidates_.end(),
                          [](const RelocatedStorage* a, const RelocatedStorage* b) {
                              return a->va != b->va ? a->va < b->va : (a->size != b->size ? a->size < b->size : a < b);
                          });
                flush_storage_candidates_.erase(
                    std::unique(flush_storage_candidates_.begin(), flush_storage_candidates_.end()),
                    flush_storage_candidates_.end());
            } else {
                // #2154: translated-window indexed flush visits only storage homes overlapping a dirty
                // 64 KiB slot plus unindexed entries: O(dirty + unindexed) instead of O(storage_relocations_).
                storage_slot_tracker_.collect_candidates(
                    flush_dirty_slots_, &flush_visit_keys_, &flush_storage_candidates_,
                    [](const RelocatedStorage* a, const RelocatedStorage* b) {
                        return a->va != b->va ? a->va < b->va : (a->size != b->size ? a->size < b->size : a < b);
                    });
            }
            for (RelocatedStorage* r : flush_storage_candidates_) {
                visit_storage(*r);
            }
            storage_skipped += static_cast<uint64_t>(storage_relocations_.size() - flush_storage_candidates_.size());
            if (flush_storage_job_count_ != 0) {
                // The write tracking takes, the hashes and the copies of changed ranges run without the
                // lock, so recording threads binding storage ranges and relocation misses are not held
                // behind them. The window marks were taken above and each range's cursor is taken right
                // before its bytes are read, as on the locked path: a write racing the hash is reported to
                // the next flush.
                lock.unlock();
                // A changed range is encoded straight from the bytes it was hashed from (one copy, while
                // they are still in cache) to the home taken under the lock; the packets of an entry found
                // stale when applying are patched to Nops below.
                // Single-pass block + root hash (skipping clean 64 KiB window slots when write marks
                // vouch) and changed-block encoding straight from the hashed bytes (#2419).
                const auto hash_and_encode_job = [&](StorageHashJob& job, const uint8_t* src) {
                    storage_block_diff::DirtySlotFilter filter{};
                    if (window_indexed && job.marks_vouch && job.size > storage_block_diff::kBlockBytes &&
                        os::guest_window::in_window(job.cpu) &&
                        job.size <= os::guest_window::kWindowBase + os::guest_window::kWindowMaxSize - job.cpu) {
                        flush_marked_.clear();
                        if (mark_pass_.take(job.cpu, static_cast<size_t>(job.size), &flush_marked_))
                            filter = {job.cpu, os::guest_window::kSlotBytes, flush_marked_.data(), flush_marked_.size()};
                    }
                    job.packets_begin = encoder.size();
                    const auto res = storage_block_diff::hash_and_encode(
                        encoder, job.buffer_id, job.offset, src, job.size, job.ever_uploaded ? &job.prev_blocks : nullptr,
                        job.last_hash, job.ever_uploaded, filter.slot_bytes ? &filter : nullptr, kMaxWriteChunk, &job.blocks);
                    job.packets_end = encoder.size();
                    job.hash = res.root_hash;
                    job.changed = res.changed;
                    job.upload_bytes = res.upload_bytes;
                };
                const auto hash_job = [&](StorageHashJob& job, const uint8_t* host) {
                    job.host = reinterpret_cast<uintptr_t>(host);
                    job.read_ok = true;
                    // (native_unwritten on the job's copy of the cursor.)
                    flush_native_written_.clear();
                    const bool ok = os::take_written_pages(host, job.size, &job.write_cursor, &flush_native_written_);
                    const bool primed = job.write_primed;
                    job.write_primed = ok;
                    if (ok && primed && flush_native_written_.empty() && job.marks_vouch) {
                        return;  // no page written since the last hash: same bytes
                    }
                    // Pages of the range were written since its last upload (proved by the tracking): counted
                    // as hashed-identical / changed, to tell whether skipping the hash there would pay.
                    job.tracked_written = ok && primed && job.marks_vouch && job.ever_uploaded;
                    hash_and_encode_job(job, host);
                };
                // The jobs are in guest VA order: neighbouring ranges share one view (one arena lock round
                // trip) when their span is mapped in one piece, bounded so the arena lock is not held long.
                constexpr uint64_t kRunGap = uint64_t{64} << 10;
                constexpr uint64_t kRunMax = uint64_t{4} << 20;
                // The bytes of a range that is not mapped in one piece go through one scratch for the whole
                // flush (a job's bytes are encoded straight away). A buffer per job slot kept every slot's
                // high-water size for the life of the device (~0.2 GiB untagged, #2419).
                std::vector<uint8_t>& unmapped_bytes = flush_sparse_.unmapped_bytes;
                for (size_t i = 0; i < flush_storage_job_count_;) {
                    const uint64_t lo = flush_storage_jobs_[i].cpu;
                    uint64_t hi = lo + flush_storage_jobs_[i].size;
                    size_t end = i + 1;
                    while (end < flush_storage_job_count_) {
                        const StorageHashJob& next = flush_storage_jobs_[end];
                        if (next.cpu < lo || next.cpu > hi + kRunGap) {
                            break;
                        }
                        const uint64_t next_hi = std::max(hi, next.cpu + next.size);
                        if (next_hi - lo > kRunMax) {
                            break;
                        }
                        hi = next_hi;
                        ++end;
                    }
                    for (size_t k = i; k < end; ++k) {
                        StorageHashJob& job = flush_storage_jobs_[k];
                        job.host = 0;
                        job.read_ok = false;
                        job.changed = false;
                    }
                    bool done = false;
                    if (end - i > 1 && lo != 0) {
                        const com::GuestRangeView view(lo, static_cast<size_t>(hi - lo));
                        if (view.data() != nullptr) {
                            for (size_t k = i; k < end; ++k) {
                                StorageHashJob& job = flush_storage_jobs_[k];
                                hash_job(job, view.data() + (job.cpu - lo));
                            }
                            done = true;
                        }
                    }
                    for (size_t k = i; k < end && !done; ++k) {
                        StorageHashJob& job = flush_storage_jobs_[k];
                        const bool gpu_pt = os::xmem_windows::has_gpu_page_mappings_in_range(job.va, job.size);
                        if (!gpu_pt) {
                            const com::GuestRangeView view(job.cpu, static_cast<size_t>(job.size));
                            if (view.data() != nullptr) {
                                hash_job(job, view.data());
                            }
                        }
                        if (job.host == 0 && !flush_sparse_job(flush_sparse_, encoder, job, seq, kMaxWriteChunk) &&
                            (gpu_pt || guest_byte_readable(job.cpu))) {
                            unmapped_bytes.resize(static_cast<size_t>(job.size));
                            job.read_ok = gpu_pt ? streamed_residency::read_gpu_window_best_effort(
                                                       job.va, job.cpu, unmapped_bytes.data(), unmapped_bytes.size())
                                                 : read_guest_best_effort(job.cpu, unmapped_bytes.data(), unmapped_bytes.size());
                            if (job.read_ok) {
                                hash_and_encode_job(job, unmapped_bytes.data());
                            }
                        }
                    }
                    i = end;
                }
                if (unmapped_bytes.capacity() > (size_t{1} << 20)) {
                    std::vector<uint8_t>().swap(unmapped_bytes);  // do not keep a large copy between flushes
                }
                lock.lock();
                for (size_t i = 0; i < flush_storage_job_count_; ++i) {
                    StorageHashJob& job = flush_storage_jobs_[i];
                    // Evicted (or evicted and placed again) meanwhile: the new entry is unprimed.
                    const auto it = storage_relocations_.find(RelocatedStorageKey{job.va, job.size, job.dedicated});
                    if (it == storage_relocations_.end() || &it->second != job.entry ||
                        it->second.created_epoch != job.created_epoch) {
                        // Its home may belong to another range by now: drop the packets encoded for it.
                        for (size_t at = job.packets_begin; at < job.packets_end;) {
                            GpuPacketHeader header{};
                            std::memcpy(&header, encoder.data() + at, sizeof(header));
                            header.opcode = static_cast<uint16_t>(GpuOpcode::Nop);
                            encoder.patch(at, &header, sizeof(header));
                            at += sizeof(header) + header.payload_bytes;
                        }
                        continue;
                    }
                    RelocatedStorage& r = it->second;
                    r.write_cursor = job.write_cursor;
                    r.write_primed = job.write_primed;
                    if (job.tracked_written && job.read_ok) {
                        count_work(job.changed ? Work::FlushStorageTrackedChanged : Work::FlushStorageTrackedIdentical);
                    }
                    r.block_hashes.swap(job.changed ? job.blocks : job.prev_blocks);
                    if (job.changed) {
                        r.last_hash = job.hash;
                        r.ever_uploaded = true;
                        job.upload = true;
                    }
                    if (window_indexed) {
                        if (job.read_ok && r.ever_uploaded && !r.hash_next_flush && os::guest_window::translated(job.cpu)) {
                            storage_slot_tracker_.index(&r, job.cpu, r.size);
                        } else {
                            storage_slot_tracker_.mark_unindexed(&r);
                        }
                    } else {
                        reindex_storage(r, job.read_ok ? job.host : 0, false, job.upload);
                    }
                }
            }
        } else {
            for (auto& [key, r] : storage_relocations_) {
                visit_storage(r);
            }
        }
        if (indexed || window_indexed) {
            count_work(Work::FlushStorageCompared, storage_compared);
            count_work(Work::FlushStorageSkipped, storage_skipped);
        }
    }
    // The changed ranges hashed without the lock (their packets are encoded already). A home handed to
    // another range after this point is the same case as on the locked path (whose packets were encoded
    // but not yet submitted either).
    for (size_t i = 0; i < flush_storage_job_count_; ++i) {
        StorageHashJob& job = flush_storage_jobs_[i];
        if (job.upload) {
            count_work(Work::BufferUploads);
            note_upload(job.upload_bytes);
            reloc_home_stats::global().note_dirty_upload(job.upload_bytes);
        }
    }
    maybe_flush_chunk();
    // Relocated index / vertex buffers (G58): re-upload ring buffers the title wrote since.
    {
        std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
        flush_visit_keys_.clear();
        if (indexed) {
            // As the uniform and storage ranges above: the entries a take reported (or whose take
            // failed) are visited; a primed entry no take named is unchanged since its last comparison.
            ia_page_index_.collect_pages(flush_dirty_pages_, os::kWrittenPageSize, &flush_visit_keys_);
            for (const auto& h : flush_taken_failed_) {
                ia_page_index_.collect_range(h.first, h.second, &flush_visit_keys_);
            }
            for (const void* key : flush_visit_keys_) {
                RelocatedIa* r = const_cast<RelocatedIa*>(static_cast<const RelocatedIa*>(key));
                if (r->index_primed && r->visit_seq != seq && r->visit_seq + 1 < seq) {
                    r->write_cursor = flush_from;
                }
                r->visit_seq = seq;
            }
            for (const void* key : crosscheck_ia_) {
                const RelocatedIa* r = static_cast<const RelocatedIa*>(key);
                if (r->visit_seq == seq || !r->index_primed) {
                    count_work(Work::FlushCrosscheckLate);
                } else {
                    count_work(Work::FlushCrosscheckMisses);
                    std::fprintf(stderr, "[flush-crosscheck] ia range 0x%llx (%llu bytes) changed unreported\n",
                                 static_cast<unsigned long long>(r->va), static_cast<unsigned long long>(r->size));
                }
            }
            crosscheck_ia_.clear();
        }
        uint64_t ia_compared = 0, ia_skipped = 0;
        auto visit_ia = [&](RelocatedIa& r) {
            bool index_skip = false;
            if (indexed && r.index_primed && r.visit_seq != seq) {
                uintptr_t lo = 0, hi = 0;
                index_skip = ia_page_index_.range_of(&r, &lo, &hi) && ranges_cover(flush_taken_ok_, lo, hi);
            }
            if (indexed) {
                ++(index_skip ? ia_skipped : ia_compared);
            }
            if (index_skip && !crosscheck) {
                return;
            }
            if (indexed && r.index_primed && r.visit_seq != seq && r.visit_seq + 1 < seq) {
                r.write_cursor = flush_from;
            }
            if (crosscheck && !index_skip && r.index_primed && r.visit_seq != seq) {
                count_work(Work::FlushCrosscheckMisses);
                std::fprintf(stderr, "[flush-crosscheck] ia range 0x%llx (%llu bytes) not a flush candidate\n",
                             static_cast<unsigned long long>(r.va), static_cast<unsigned long long>(r.size));
            }
            r.visit_seq = seq;
            uintptr_t seen_host = 0;
            bool uploaded = false;
            const uint64_t cpu = cpu_address_for_gpu(r.va);
            const auto reindex = [&]() {
                if (window_indexed) {
                    if (os::guest_window::translated(cpu)) {
                        ia_slot_tracker_.index(&r, cpu, r.size);
                    } else {
                        ia_slot_tracker_.mark_unindexed(&r);
                    }
                    return;
                }
                if (!indexed) {
                    return;
                }
                if (index_skip && uploaded) {
                    crosscheck_ia_.insert(&r);
                }
                if (seen_host != 0) {
                    const uintptr_t hi = seen_host + static_cast<uintptr_t>(r.size);
                    ia_page_index_.add(&r, seen_host, hi);
                    r.index_primed = ranges_cover(flush_taken_ok_, seen_host, hi);
                } else {
                    ia_page_index_.remove(&r);
                    r.index_primed = false;
                }
                if (r.index_primed) {
                    ia_unprimed_.erase(&r);
                } else {
                    ia_unprimed_.insert(&r);
                }
            };
            if (unwritten(cpu, r.size)) {
                if (window_indexed) {
                    ++ia_skipped;
                }
                reindex();
                return;  // (uploaded when it was created)
            }
            if (window_indexed) {
                ++ia_compared;
            }
            // R40: as above, hash in place and copy only a changed range.
            uint64_t hash = 0;
            bool mapped = false;
            bool unchanged = false;
            const bool gpu_pt = os::xmem_windows::has_gpu_page_mappings_in_range(r.va, r.size);
            if (!gpu_pt) {
                const com::GuestRangeView view(cpu, static_cast<size_t>(r.size));  // holds the arena lock
                if (view.data() != nullptr) {
                    mapped = true;
                    seen_host = reinterpret_cast<uintptr_t>(view.data());
                    if (native_unwritten(r.write_cursor, r.write_primed, view.data(), r.size)) {
                        unchanged = true;  // no page written since the last hash: same bytes
                    } else {
                        hash = content_hash(view.data(), static_cast<size_t>(r.size));
                        if (hash == r.last_hash) {
                            unchanged = true;
                        } else {
                            flush_bytes_scratch_.assign(view.data(), view.data() + r.size);
                        }
                    }
                }
            }
            if (unchanged) {
                reindex();
                return;
            }
            if (!mapped) {
                if (!gpu_pt && !guest_byte_readable(cpu)) {
                    if (window_indexed) {
                        ia_slot_tracker_.mark_unindexed(&r);
                    } else {
                        reindex();
                    }
                    return;
                }
                flush_bytes_scratch_.resize(static_cast<size_t>(r.size));
                if (!(gpu_pt ? streamed_residency::read_gpu_window_best_effort(
                                   r.va, cpu, flush_bytes_scratch_.data(), flush_bytes_scratch_.size())
                             : read_guest_best_effort(cpu, flush_bytes_scratch_.data(), flush_bytes_scratch_.size()))) {
                    if (window_indexed) {
                        ia_slot_tracker_.mark_unindexed(&r);
                    } else {
                        reindex();
                    }
                    return;
                }
                hash = content_hash(flush_bytes_scratch_.data(), flush_bytes_scratch_.size());
                if (hash == r.last_hash) {
                    reindex();
                    return;
                }
            }
            flush_bytes_scratch_.resize(static_cast<size_t>(r.buffer_bytes), 0);
            for (uint64_t off = 0; off < r.buffer_bytes; off += kMaxWriteChunk) {
                const uint64_t n = std::min<uint64_t>(kMaxWriteChunk, r.buffer_bytes - off);
                encoder.write_buffer(r.buffer_id, static_cast<uint32_t>(off), flush_bytes_scratch_.data() + off,
                                     static_cast<uint32_t>(n));
            }
            count_work(Work::BufferUploads);
            note_upload(r.buffer_bytes);
            r.last_hash = hash;
            uploaded = true;
            reindex();
        };
        if (indexed && !crosscheck) {
            flush_ia_candidates_.clear();
            flush_ia_candidates_.reserve(flush_visit_keys_.size() + ia_unprimed_.size());
            for (const void* key : flush_visit_keys_) {
                flush_ia_candidates_.push_back(const_cast<RelocatedIa*>(static_cast<const RelocatedIa*>(key)));
            }
            flush_ia_candidates_.insert(flush_ia_candidates_.end(), ia_unprimed_.begin(), ia_unprimed_.end());
            std::sort(flush_ia_candidates_.begin(), flush_ia_candidates_.end(),
                      [](const RelocatedIa* a, const RelocatedIa* b) {
                          return a->va != b->va ? a->va < b->va : (a->size != b->size ? a->size < b->size : a < b);
                      });
            flush_ia_candidates_.erase(
                std::unique(flush_ia_candidates_.begin(), flush_ia_candidates_.end()),
                flush_ia_candidates_.end());
            for (RelocatedIa* r : flush_ia_candidates_) {
                visit_ia(*r);
            }
            ia_skipped += static_cast<uint64_t>(ia_relocations_.size() - flush_ia_candidates_.size());
        } else if (window_indexed) {
            ia_slot_tracker_.collect_candidates(
                flush_dirty_slots_, &flush_visit_keys_, &flush_ia_candidates_,
                [](const RelocatedIa* a, const RelocatedIa* b) {
                    return a->va != b->va ? a->va < b->va : (a->size != b->size ? a->size < b->size : a < b);
                });
            for (RelocatedIa* r : flush_ia_candidates_) {
                visit_ia(*r);
            }
            ia_skipped += static_cast<uint64_t>(ia_relocations_.size() - flush_ia_candidates_.size());
        } else {
            for (auto& [key, r] : ia_relocations_) {
                visit_ia(r);
            }
        }
        if (indexed || window_indexed) {
            count_work(Work::FlushIaCompared, ia_compared);
            count_work(Work::FlushIaSkipped, ia_skipped);
        }
    }
    if (flush_bytes_scratch_.capacity() > (uint64_t{1u} << 20)) {
        std::vector<uint8_t>().swap(flush_bytes_scratch_);
    }
    // R13 Task 4 (#2419): trim inactive flush_storage_jobs_ vectors and large flush_sparse_.unmapped_bytes.
    constexpr size_t kMaxRetainedBlockHashes = 4096;
    for (size_t i = flush_storage_job_count_; i < flush_storage_jobs_.size(); ++i) {
        std::vector<uint64_t>().swap(flush_storage_jobs_[i].prev_blocks);
        std::vector<uint64_t>().swap(flush_storage_jobs_[i].blocks);
    }
    for (size_t i = 0; i < flush_storage_job_count_; ++i) {
        if (flush_storage_jobs_[i].prev_blocks.capacity() > kMaxRetainedBlockHashes) {
            std::vector<uint64_t>().swap(flush_storage_jobs_[i].prev_blocks);
        } else {
            flush_storage_jobs_[i].prev_blocks.clear();
        }
        if (flush_storage_jobs_[i].blocks.capacity() > kMaxRetainedBlockHashes) {
            std::vector<uint64_t>().swap(flush_storage_jobs_[i].blocks);
        } else {
            flush_storage_jobs_[i].blocks.clear();
        }
    }
    if (flush_storage_jobs_.size() > 64 && flush_storage_jobs_.size() > flush_storage_job_count_ * 2) {
        flush_storage_jobs_.resize(std::max<size_t>(flush_storage_job_count_, 64));
        flush_storage_jobs_.shrink_to_fit();
    }
    flush_storage_job_count_ = 0;
    if (flush_sparse_.unmapped_bytes.capacity() > (size_t{1u} << 20)) {
        std::vector<uint8_t>().swap(flush_sparse_.unmapped_bytes);
    } else {
        flush_sparse_.unmapped_bytes.clear();
    }
}

bool Device::relocate_uniform(uint64_t va, uint64_t size, uint64_t binding_size, uint32_t* buffer_id,
                              uint64_t* offset) {
    constexpr uint64_t kChunk = 1u << 20;
    const uint64_t need = align_up(std::max(size, binding_size), bridge::kUniformOffsetAlignment);
    if (size == 0 || need > (64u << 10)) {
        return false;
    }
    uint8_t probe = 0;
    if (!com::read_guest(cpu_address_for_gpu(va), &probe, 1)) {
        return false;  // GPU-only memory: no bytes to copy
    }
    if (std::lock_guard<std::mutex> sl(storage_relocation_mutex_);
        find_shared_storage_home_for_uniform<decltype(storage_relocations_), RelocatedStorageKey>(
            storage_relocations_, va, need, bridge::kUniformOffsetAlignment,
            [&](RelocatedStorage& rs) { touch_storage_lru(rs, present_epoch()); }, buffer_id, offset)) return true;
    std::lock_guard<std::mutex> lock(relocation_mutex_);
    uint64_t present = present_epoch();
    auto it = relocations_.find({va, size, need});
    if (it == relocations_.end()) {
        // Keep enough homes for a full 3D frame of unaligned/raw per-draw CBVs (~15k-30k) and never
        // recycle an in-flight home's GPU memory before kReuseAfterPresents presents have passed
        // (#3380: immediate reuse overwrote earlier draws' cb2_ vertex headers in the same frame).
        constexpr size_t kSoftMaxEntries = 32768;
        constexpr size_t kHardMaxEntries = 65536;
        constexpr uint64_t kReuseAfterPresents = 3;
        if (relocations_.size() >= kSoftMaxEntries && !relocation_lru_.empty()) {
            const auto lru = relocations_.find(relocation_lru_.front());
            const bool settled = present >= lru->second.last_used_present + kReuseAfterPresents;
            if (settled || relocations_.size() >= kHardMaxEntries) {
                relocation_lru_.pop_front();
                if (settled) {
                    relocation_free_[{lru->second.size, std::get<2>(lru->first)}].emplace_back(lru->second.buffer_id,
                                                                                                 lru->second.offset);
                }
                uniform_page_index_.remove(&lru->second);
                crosscheck_uniforms_.erase(&lru->second);
                uniform_unprimed_.erase(&lru->second);
                uniform_slot_tracker_.erase(&lru->second);
                relocations_.erase(lru);
                relocation_evictions_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        RelocatedUniform r;
        r.va = va;
        r.size = size;
        r.last_used_present = present;
        auto& free_homes = relocation_free_[{size, need}];
        if (!free_homes.empty()) {
            r.buffer_id = free_homes.back().first;
            r.offset = free_homes.back().second;
            free_homes.pop_back();
        } else {
            // A fresh home: the chunk is zero-initialised, so the bytes past `size` stay zero
            // (zero-extension for WebGPU's minimum binding size, not data).
            if (relocation_buffer_ == 0 || relocation_used_ + need > kChunk) {
                relocation_buffer_ = allocate_id();
                CommandEncoder enc;
                enc.create_buffer(relocation_buffer_, GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst, kChunk);
                submit(enc);
                relocation_used_ = 0;
            }
            r.buffer_id = relocation_buffer_;
            r.offset = relocation_used_;
            relocation_used_ += need;
        }
        it = relocations_.emplace(std::make_tuple(va, size, need), std::move(r)).first;
        it->second.lru_pos = relocation_lru_.insert(relocation_lru_.end(), it->first);
        uniform_unprimed_.insert(&it->second);  // new: compared at the next flush
        uniform_slot_tracker_.note_new(&it->second);
    } else {
        it->second.last_used_present = present;
        relocation_lru_.splice(relocation_lru_.end(), relocation_lru_, it->second.lru_pos);  // most recent
    }
    *buffer_id = it->second.buffer_id;
    *offset = it->second.offset;
    return true;
}

size_t Device::address_texture_count() const {
    std::lock_guard<std::mutex> lock(address_textures_mutex_);
    return address_textures_.size();
}
uint64_t Device::address_texture_resident_bytes() const {
    std::lock_guard<std::mutex> lock(address_textures_mutex_);
    return address_texture_resident_bytes_;
}

size_t Device::relocated_uniform_count() const {
    std::lock_guard<std::mutex> lock(relocation_mutex_);
    return relocations_.size();
}

bool Device::relocate_storage_buffer(uint64_t va, uint64_t size, uint32_t* buffer_id, uint64_t* offset,
                                     bool require_zero_offset) {
    constexpr uint64_t kStorageOffsetAlignment = 256;
    constexpr uint64_t kChunk = uint64_t{4u} << 20;
    constexpr uint64_t kMaxBytes = std::max(bridge::kRawRootWideBytes, uint64_t{16u} << 20);
    // A home is only handed to another range once the presents since its last use guarantee that
    // every submission that bound it is behind a Present in the packet stream (#663): the browser
    // worker applies a frame's buffer writes before that frame's draws, and a title recording one
    // frame ahead binds a home one present before the submission that reads it executes.
    constexpr uint64_t kReuseAfterPresents = 3;
    // Past this many entries (or bytes of homes) the least recently used one is evicted even if it
    // is recent.
    constexpr size_t kHardMaxEntries = kStorageRelocationHardEntries;
    constexpr uint64_t kHardMaxBytes = kStorageRelocationHardBytes;

    if (va == 0 || size == 0 || size > kMaxBytes || buffer_id == nullptr || offset == nullptr) {
        return false;
    }
    const bool wide = !require_zero_offset && size == bridge::kRawRootWideBytes &&
                      (va & (bridge::kRawRootWideAlign - 1u)) == 0;
    const uint64_t cpu_va = cpu_address_for_gpu(va);
    uint8_t probe = 0;
    if (!wide && !com::read_guest(cpu_va, &probe, 1)) {  // a wide raw root window: read_sparse_range
        return false;  // unmapped / GPU-only memory: no bytes to copy
    }

    const uint64_t need = align_up(size, kStorageOffsetAlignment);
    const bool dedicated = require_zero_offset || wide || need > kChunk;
    const RelocatedStorageKey key{va, size, dedicated};

    uint64_t present = present_epoch();
    // A hit only touches the LRU; false on a miss. Called with storage_relocation_mutex_ held.
    // Also hits covering homes (256B aligned sub-offset, or exact same VA at offset 0 when
    // require_zero_offset is set) so overlapping views emit 0 WriteBuffer bytes (#2419).
    const auto take_hit = [&]() {
        const auto it = storage_relocations_.find(key);
        if (it != storage_relocations_.end()) {
            touch_storage_lru(it->second, present);
            *buffer_id = it->second.buffer_id;
            *offset = it->second.offset;
            return reloc_home_stats::global().note_hit();
        }
        return upload_diff::find_covering_storage_home<decltype(storage_relocations_), RelocatedStorageKey>(
                   storage_relocations_, va, size, kStorageOffsetAlignment, kMaxBytes,
                   [&](RelocatedStorage& rs) { touch_storage_lru(rs, present); }, buffer_id, offset,
                   require_zero_offset) && reloc_home_stats::global().note_hit();
    };
    uint64_t home_va = va, home_size = size, home_need = need;
    {
        std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
        if (take_hit()) {
            return true;
        }
        if (wide) {
            const auto wt = wide_storage::choose_wide_target(storage_relocations_, storage_wide_keys_, va, size);
            auto plan = wide_storage::plan_wide_eviction(storage_relocations_, storage_wide_keys_, wt.va, wt.size,
                                                         align_up(wt.size, kStorageOffsetAlignment), present,
                                                         kReuseAfterPresents, kRawRootWideBudgetBytes);
            if (!plan.allowed && wt.coalesced) {
                plan = wide_storage::plan_wide_eviction(storage_relocations_, storage_wide_keys_, va, size, need,
                                                        present, kReuseAfterPresents, kRawRootWideBudgetBytes);
            } else if (plan.allowed && wt.coalesced) {
                home_va = wt.va;
                home_size = wt.size;
                home_need = align_up(home_size, kStorageOffsetAlignment);
            }
            if (!plan.allowed) {
                count_work(Work::StorageWideRefused);
                return false;
            }
        }
    }

    // Miss: read and hash the guest bytes (up to 16 MiB) without the lock, so recording threads that
    // hit (and refresh_memory_bind_groups) are not held behind the copy. A guest write racing the read
    // is caught like any other: the new entry is unprimed and compared at the next flush. If a flush ran
    // during the read it may have taken the write marks of a write that landed after it, so the entry is
    // then marked hash_next_flush.
    const uint64_t flush_epoch_before = flush_epoch_.load(std::memory_order_acquire);
    const uint64_t home_cpu_va = home_va == va ? cpu_va : cpu_address_for_gpu(home_va);
    std::vector<uint8_t> bytes(static_cast<size_t>(home_size), 0);
    const bool gpu_pt = os::xmem_windows::has_gpu_page_mappings_in_range(home_va, home_size);
    if (!(gpu_pt ? streamed_residency::read_gpu_window_best_effort(home_va, home_cpu_va, bytes.data(), bytes.size())
                 : ((wide && storage_sparse_sync::read_sparse_range(home_cpu_va, home_size, bytes.data())) ||
                    read_guest_best_effort(home_cpu_va, bytes.data(), bytes.size())))) {
        return false;
    }
    std::vector<uint64_t> init_blocks;
    const uint64_t hash = storage_block_diff::hash_blocks_and_root(bytes.data(), home_size, &init_blocks);
    const uint64_t write_len = align_up(home_size, 4u);
    bytes.resize(static_cast<size_t>(write_len), 0);
    // Plan non-zero spans outside the lock without speculatively encoding WriteBuffer packets or
    // touching ring_bytes stats; we decide fresh vs reused slot first and encode exactly once (#2419).
    std::vector<upload_diff::DirtySpan> fresh_spans;
    const uint64_t fresh_upload_bytes = reloc_policy::plan_fresh_nonzero_spans(bytes.data(), write_len, &fresh_spans);

    std::unique_lock<std::mutex> lock(storage_relocation_mutex_);
    present = std::max(present, present_epoch());
    if (take_hit()) {
        return true;  // another thread placed the same range meanwhile
    }
    const RelocatedStorageKey place_key{home_va, home_size, dedicated};
    if (const auto pit = storage_relocations_.find(place_key); pit != storage_relocations_.end()) {
        touch_storage_lru(pit->second, present);
        *buffer_id = pit->second.buffer_id;
        *offset = pit->second.offset + (va - home_va);
        return reloc_home_stats::global().note_hit();
    }
    wide_storage::WideEvictionPlan<decltype(storage_relocations_), RelocatedStorageKey> wide_ev{};
    wide_ev.reuse_victim = storage_relocations_.end();
    if (wide) {
        wide_ev = wide_storage::plan_wide_eviction(storage_relocations_, storage_wide_keys_, home_va, home_size,
                                                   home_need, present, kReuseAfterPresents, kRawRootWideBudgetBytes);
        if (!wide_ev.allowed) {
            count_work(Work::StorageWideRefused);
            return false;
        }
    }
    count_work(Work::StorageRelocationMisses);
    reloc_policy_stats_.note_miss(
        home_va, dedicated,
        reloc_policy::is_unaligned_resource_va<d3d::GpuVaResolution>(bridge_.get(), home_va, kStorageOffsetAlignment,
                                                                     require_zero_offset),
        fresh_upload_bytes);

    CommandEncoder enc;
    uint32_t target_buf = 0;
    uint64_t target_off = 0, target_cap = 0, prior_dirty_end = 0;
    auto& dirty_tracker = reloc_policy::global_slot_dirty_tracker();

    std::vector<uint32_t> emptied_chunks;  // shared chunks that lost a home in this call (#2093)
    CommandEncoder released;               // their destroys
    const auto erase_entry = [&](std::map<RelocatedStorageKey, RelocatedStorage>::iterator it,
                                 reloc_policy::EvictReason reason) {
        reloc_home_stats::global().note_evict(it->second.va, it->second.size, it->second.dedicated, reason);
        storage_relocation_lru_.erase(&it->second.lru_node);
        storage_dedicated_bytes_.store(storage_relocation_lru_.dedicated_bytes(), std::memory_order_relaxed);
        storage_relocation_bytes_ -= std::min(storage_relocation_bytes_, it->second.slot_capacity);
        if (it->second.wide) {
            storage_wide_bytes_ -= std::min(storage_wide_bytes_, it->second.slot_capacity);
            wide_storage::erase_wide_key(storage_wide_keys_, it->first);
        }
        if (!it->second.dedicated) {
            const uint32_t chunk = it->second.buffer_id;
            auto live_it = storage_relocation_chunk_live_.find(chunk);
            if (live_it != storage_relocation_chunk_live_.end() && live_it->second > 0) {
                --live_it->second;
            }
            emptied_chunks.push_back(chunk);
        }
        const uint64_t hkey = storage_home_key(it->second.buffer_id, it->second.offset);
        storage_home_index_.erase(hkey);
        storage_home_spans_.erase(hkey);
        storage_page_index_.remove(&it->second);
        crosscheck_storage_.erase(&it->second);
        storage_unprimed_.erase(&it->second);
        storage_slot_tracker_.erase(&it->second);
        reloc_policy_stats_.note_eviction(it->second.va, reason);
        storage_relocations_.erase(it);
        relocation_evictions_.fetch_add(1, std::memory_order_relaxed);
    };
    const auto destroy_dedicated = [&](uint32_t old_id) {
        bridge_->unregister_resource(old_id);
        bridge_->advance_present_frame(presents(), enc);
        bridge_->destroy_or_defer_resource(old_id, enc);
        storage_relocation_buffers_.erase(
            std::remove(storage_relocation_buffers_.begin(), storage_relocation_buffers_.end(), old_id),
            storage_relocation_buffers_.end());
        note_storage_home_buffer(old_id, false);
        dirty_tracker.clear_buffer(this, old_id);
    };
    const auto over_hard_bound = [&] {
        return reloc_policy::over_hard_bound(storage_relocations_.size(), storage_relocation_bytes_, home_need,
                                             kHardMaxEntries, kHardMaxBytes);
    };
    // Unified soft-cap accounting across wide + non-wide homes (cold wide homes >= kColdReclaimIdlePresents).
    for (auto sub_it : wide_ev.retire_subhomes) {
        destroy_dedicated(sub_it->second.buffer_id);
        erase_entry(sub_it, reloc_policy::EvictReason::SoftBytes);
    }
    if (wide_ev.reuse_victim != storage_relocations_.end()) {
        target_buf = wide_ev.reuse_victim->second.buffer_id;
        target_off = wide_ev.reuse_victim->second.offset;
        target_cap = wide_ev.reuse_victim->second.slot_capacity;
        prior_dirty_end = dirty_tracker.lookup_dirty_end(this, target_buf, target_off, target_cap);
        erase_entry(wide_ev.reuse_victim, reloc_policy::EvictReason::SoftBytes);
    } else if (!wide_ev.evict_victims.empty()) {
        for (auto ev_it : wide_ev.evict_victims) {
            destroy_dedicated(ev_it->second.buffer_id);
            erase_entry(ev_it, reloc_policy::EvictReason::SoftBytes);
        }
    } else if (reloc_policy::over_soft_bound(storage_relocations_.size(), storage_relocation_bytes_, home_need) ||
               over_hard_bound()) {
        const bool forced = over_hard_bound();
        const auto entry_of = [&](const StorageLru::Node& n) {
            return storage_relocations_.find(RelocatedStorageKey{n.entry->va, n.entry->size, n.entry->dedicated});
        };
        auto reuse_it = storage_relocations_.end();
        size_t looked = 0;
        if (const StorageLru::Node* n = storage_relocation_lru_.find_reuse(
                present, forced, home_need, dedicated, kReuseAfterPresents, &looked, max_reuse_capacity(home_need))) {
            reuse_it = entry_of(*n);
        }
        count_work(Work::StorageReuseScanSteps, looked);
        bool dropped = false;
        if (reuse_it != storage_relocations_.end()) {
            const uint64_t cand_dirty = dirty_tracker.lookup_dirty_end(
                this, reuse_it->second.buffer_id, reuse_it->second.offset, reuse_it->second.slot_capacity);
            if (reloc_policy::should_prefer_fresh_dedicated_home(dedicated, cand_dirty, write_len, fresh_upload_bytes)) {
                destroy_dedicated(reuse_it->second.buffer_id);
            } else {
                target_buf = reuse_it->second.buffer_id;
                target_off = reuse_it->second.offset;
                target_cap = reuse_it->second.slot_capacity;
                prior_dirty_end = cand_dirty;
            }
            erase_entry(reuse_it, reloc_policy::classify_eviction(forced, reloc_policy::over_soft_bytes(storage_relocation_bytes_, home_need)));
            dropped = true;
        }
        size_t soft_evicts = 0;
        while (!storage_relocation_lru_.empty()) {
            const StorageLru::Node& front = *storage_relocation_lru_.front();
            const bool hard = over_hard_bound();
            const bool soft_bytes = !hard && reloc_policy::over_soft_bytes(storage_relocation_bytes_, home_need) && soft_evicts < reloc_policy::kSoftByteEvictCap;
            const bool soft_entries = !hard && storage_relocations_.size() >= reloc_policy::soft_max_entries() && soft_evicts < reloc_policy::kSoftByteEvictCap;
            const bool can_evict = hard || (front.entry != nullptr && front.entry->wide
                                                ? reloc_policy::can_evict_soft_wide_home(present, front.last_used_present)
                                                : reloc_policy::can_evict_soft_home(present, front.last_used_present));
            if (!hard && (!can_evict || (dropped && !soft_bytes && !soft_entries))) break;
            const auto lru_it = entry_of(front);
            if (!lru_it->second.dedicated) {
                if (hard || reloc_policy::can_recycle_shared_slot(present, front.last_used_present, kReuseAfterPresents)) {
                    storage_relocation_free_.emplace(lru_it->second.slot_capacity, std::make_pair(lru_it->second.buffer_id, lru_it->second.offset));
                }
            } else {
                destroy_dedicated(lru_it->second.buffer_id);
            }
            erase_entry(lru_it, reloc_policy::classify_eviction(hard, soft_bytes));
            dropped = true;
            if (soft_bytes || soft_entries) ++soft_evicts;
        }
    }
    if (reloc_policy::over_soft_bytes(storage_relocation_bytes_, home_need)) {
        evict_non_wide_dedicated_for_soft_bytes_locked(present, home_need, enc);
    }

    if (target_buf == 0 && !dedicated) {
        const auto fit = storage_relocation_free_.lower_bound(need);
        if (fit != storage_relocation_free_.end() && fit->first <= need * 2) {
            target_cap = fit->first;
            target_buf = fit->second.first;
            target_off = fit->second.second;
            prior_dirty_end = dirty_tracker.lookup_dirty_end(this, target_buf, target_off, target_cap);
            storage_relocation_free_.erase(fit);
        }
    }
    const bool reused_slot = target_buf != 0;
    // A home is bound as a uniform buffer too: a stage reads constants through a table slot its root
    // signature declares as an SRV (the slot is decoded and relocated as one), and the consumer binds
    // a uniform entry over a buffer without uniform usage as a dummy (zeros: the 3D scene's cameras).
    constexpr uint32_t kHomeUsage = GpuBufferUsage::Storage | GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst;
    if (!reused_slot) {
        prior_dirty_end = 0;
        if (dedicated) {
            target_buf = allocate_id();
            target_off = 0;
            target_cap = home_need;
            dirty_tracker.clear_buffer(this, target_buf);
            enc.create_buffer(target_buf, kHomeUsage, target_cap);
            bridge_->register_buffer(target_buf, allocate_gpu_va(target_cap), target_cap);
            storage_relocation_buffers_.push_back(target_buf);
            note_storage_home_buffer(target_buf, true);
        } else {
            if (storage_relocation_buffer_ == 0 || storage_relocation_used_ + need > kChunk) {
                storage_relocation_buffer_ = allocate_id();
                dirty_tracker.clear_buffer(this, storage_relocation_buffer_);
                enc.create_buffer(storage_relocation_buffer_, kHomeUsage, kChunk);
                bridge_->register_buffer(storage_relocation_buffer_, allocate_gpu_va(kChunk), kChunk);
                storage_relocation_buffers_.push_back(storage_relocation_buffer_);
                note_storage_home_buffer(storage_relocation_buffer_, true);
                storage_relocation_used_ = 0;
            }
            target_buf = storage_relocation_buffer_;
            target_off = storage_relocation_used_;
            target_cap = need;
            storage_relocation_used_ += need;
        }
    }
    dirty_tracker.note_bound(this, target_buf, target_off, std::max<uint64_t>(prior_dirty_end, write_len));
    std::vector<upload_diff::DirtySpan> upload_spans;
    const uint64_t uploaded_bytes = reloc_policy::build_reloc_upload_spans(write_len, prior_dirty_end, fresh_spans, &upload_spans);
    reloc_policy_stats_.note_placement(reused_slot, uploaded_bytes);

    RelocatedStorage entry{};
    entry.va = home_va;
    entry.size = home_size;
    entry.buffer_id = target_buf;
    entry.offset = target_off;
    entry.slot_capacity = target_cap;
    entry.last_hash = hash;
    entry.block_hashes = std::move(init_blocks);
    entry.ever_uploaded = true;
    entry.hash_next_flush = (flush_epoch_before & 1u) != 0 ||
                            flush_epoch_.load(std::memory_order_acquire) != flush_epoch_before;
    entry.dedicated = dedicated;
    entry.wide = wide;
    entry.created_epoch = relocation_evictions_.load(std::memory_order_relaxed);
    const auto placed = storage_relocations_.emplace(place_key, std::move(entry)).first;
    const uint64_t hkey = storage_home_key(target_buf, target_off);
    storage_home_index_[hkey] = placed;
    storage_home_spans_[hkey] = placed;
    storage_unprimed_.insert(&placed->second);  // new: compared at the next flush
    storage_slot_tracker_.note_new(&placed->second);
    storage_relocation_lru_.push_back(&placed->second.lru_node, &placed->second, present, target_cap, dedicated);
    storage_dedicated_bytes_.store(storage_relocation_lru_.dedicated_bytes(), std::memory_order_relaxed);
    storage_relocation_bytes_ += target_cap;
    if (wide) {
        storage_wide_bytes_ += target_cap;
        storage_wide_keys_.push_back(place_key);
    }
    reloc_home_stats::global().note_miss(storage_relocations_, placed, uploaded_bytes, storage_relocation_bytes_);
    if (!dedicated) {
        ++storage_relocation_chunk_live_[target_buf];
    }
    // A shared chunk whose homes were all evicted is destroyed (its free slots go with it), so evicted
    // small relocations return their space instead of growing the chunk set over a long session.
    std::sort(emptied_chunks.begin(), emptied_chunks.end());
    emptied_chunks.erase(std::unique(emptied_chunks.begin(), emptied_chunks.end()), emptied_chunks.end());
    for (const uint32_t chunk : emptied_chunks) {
        const auto live_it = storage_relocation_chunk_live_.find(chunk);
        if (live_it == storage_relocation_chunk_live_.end() || live_it->second != 0) {
            continue;
        }
        storage_relocation_chunk_live_.erase(live_it);
        for (auto f = storage_relocation_free_.begin(); f != storage_relocation_free_.end();) {
            f = f->second.first == chunk ? storage_relocation_free_.erase(f) : std::next(f);
        }
        if (chunk == storage_relocation_buffer_) {
            storage_relocation_buffer_ = 0;
            storage_relocation_used_ = 0;
        }
        bridge_->unregister_resource(chunk);
        bridge_->advance_present_frame(presents(), released);
        bridge_->destroy_or_defer_resource(chunk, released);
        storage_relocation_buffers_.erase(
            std::remove(storage_relocation_buffers_.begin(), storage_relocation_buffers_.end(), chunk),
            storage_relocation_buffers_.end());
        note_storage_home_buffer(chunk, false);
        dirty_tracker.clear_buffer(this, chunk);
    }

    // Not submit(): the sink can block (live pump backpressure). The packets (evicted homes' destroys,
    // the new home's create and single-pass upload, emptied chunks' destroys) go out at the start of the
    // next submission, before any command list that binds the home. The queue lock is taken before the
    // relocation lock is let go so recording threads are never held behind packet encoding or queueing.
    {
        std::lock_guard<std::mutex> queue(next_submission_mutex_);
        lock.unlock();
        CommandEncoder writes;
        if (uploaded_bytes != 0) {
            for (const upload_diff::DirtySpan& sp : upload_spans) {
                for (uint64_t off = 0; off < sp.length; off += kMaxWriteChunk) {
                    const uint64_t n = std::min<uint64_t>(kMaxWriteChunk, sp.length - off);
                    writes.write_buffer(target_buf, static_cast<uint32_t>(target_off + sp.offset + off),
                                        bytes.data() + sp.offset + off, static_cast<uint32_t>(n));
                }
            }
        }
        const CommandEncoder* const batches[3] = {&enc, &writes, &released};
        for (const CommandEncoder* e : batches) {
            if (e->size() != 0) {
                next_submission_.insert(next_submission_.end(), e->data(), e->data() + e->size());
            }
        }
    }
    if (uploaded_bytes != 0) {
        count_work(Work::BufferUploads);
        note_upload(uploaded_bytes);
    }

    *buffer_id = target_buf;
    *offset = target_off + (va - home_va);
    return true;
}

bool Device::relocate_ia_buffer(uint64_t va, uint64_t size, uint32_t* buffer_id, uint64_t* offset) {
    constexpr uint64_t kMaxBytes = uint64_t{16u} << 20;
    constexpr uint64_t kMaxTotalBytes = uint64_t{256u} << 20;
    constexpr size_t kMaxEntries = 256;
    // WebGPU wants vertex buffer offsets 4-byte aligned and index offsets aligned to the index
    // size (2 or 4), so a sub-range is only served from a covering buffer at a 4-byte aligned offset.
    constexpr uint64_t kOffsetAlignment = 4;

    if (va == 0 || size == 0 || size > kMaxBytes || va + size < va || buffer_id == nullptr || offset == nullptr) {
        return false;
    }
    const uint64_t cpu_va = cpu_address_for_gpu(va);
    uint8_t probe = 0;
    if (!com::read_guest(cpu_va, &probe, 1)) {
        return false;  // unmapped / GPU-only memory: no bytes to copy
    }

    std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
    const uint64_t seq = ++ia_relocation_seq_;
    // A relocation whose [base, base + size) covers the request: the title's ring buffer pointer
    // advanced within a range already mirrored (keys sort by base VA, so scan those <= va).
    for (auto it = ia_relocations_.upper_bound(std::make_pair(va, ~uint64_t{0})); it != ia_relocations_.begin();) {
        --it;
        const uint64_t base = it->first.first;
        const uint64_t mirrored = it->first.second;
        const uint64_t delta = va - base;
        if (delta % kOffsetAlignment == 0 && delta <= mirrored && size <= mirrored - delta) {
            it->second.last_used_seq = seq;
            *buffer_id = it->second.buffer_id;
            *offset = delta;
            return true;
        }
    }

    std::vector<uint8_t> bytes(static_cast<size_t>(size), 0);
    const bool gpu_pt = os::xmem_windows::has_gpu_page_mappings_in_range(va, size);
    if (!(gpu_pt ? streamed_residency::read_gpu_window_best_effort(va, cpu_va, bytes.data(), bytes.size())
                 : read_guest_best_effort(cpu_va, bytes.data(), bytes.size()))) {
        return false;
    }
    const uint64_t hash = content_hash(bytes.data(), bytes.size());
    const uint64_t buffer_bytes = align_up(size, 4u);
    bytes.resize(static_cast<size_t>(buffer_bytes), 0);

    // Bounded like the storage relocations: the least recently bound mirror is destroyed
    // (preferring entries not used in the current frame, and deferring DestroyResource past Present
    // if a current-frame buffer had to be evicted).
    CommandEncoder enc;
    bridge_->advance_present_frame(presents(), enc);
    while (!ia_relocations_.empty() &&
           (ia_relocations_.size() >= kMaxEntries || ia_relocation_bytes_ + buffer_bytes > kMaxTotalBytes)) {
        auto lru = ia_relocations_.end();
        bool lru_in_frame = true;
        uint64_t lru_use = UINT64_MAX;
        {
            const bridge::StateBridgeDevice::ResourceUseScan use_scan(*bridge_);
            for (auto it = ia_relocations_.begin(); it != ia_relocations_.end(); ++it) {
                const bool in_frame = use_scan.in_frame(it->second.buffer_id);
                const uint64_t use = std::max(it->second.last_used_seq, use_scan.last_use_tick(it->second.buffer_id));
                if (lru == ia_relocations_.end() ||
                    (lru_in_frame && !in_frame) ||
                    (in_frame == lru_in_frame && use < lru_use)) {
                    lru = it;
                    lru_in_frame = in_frame;
                    lru_use = use;
                }
            }
        }
        bridge_->destroy_or_defer_resource(lru->second.buffer_id, enc);
        ia_relocation_bytes_ -= lru->second.buffer_bytes;
        ia_page_index_.remove(&lru->second);
        crosscheck_ia_.erase(&lru->second);
        ia_unprimed_.erase(&lru->second);
        ia_slot_tracker_.erase(&lru->second);
        ia_relocations_.erase(lru);
    }

    const uint32_t id = allocate_id();
    enc.create_buffer(id, GpuBufferUsage::Vertex | GpuBufferUsage::Index | GpuBufferUsage::CopyDst, buffer_bytes);
    for (uint64_t off = 0; off < buffer_bytes; off += kMaxWriteChunk) {
        const uint64_t n = std::min<uint64_t>(kMaxWriteChunk, buffer_bytes - off);
        enc.write_buffer(id, static_cast<uint32_t>(off), bytes.data() + off, static_cast<uint32_t>(n));
    }
    submit(enc);
    count_work(Work::BufferUploads);
    note_upload(buffer_bytes);

    RelocatedIa entry{};
    entry.va = va;
    entry.size = size;
    entry.buffer_bytes = buffer_bytes;
    entry.buffer_id = id;
    entry.last_hash = hash;
    entry.last_used_seq = seq;
    const auto placed = ia_relocations_.emplace(std::make_pair(va, size), entry).first;
    ia_unprimed_.insert(&placed->second);  // new: compared at the next flush
    ia_slot_tracker_.note_new(&placed->second);
    ia_relocation_bytes_ += buffer_bytes;

    *buffer_id = id;
    *offset = 0;
    return true;
}

size_t Device::relocated_ia_count() const {
    std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
    return ia_relocations_.size();
}

bool Device::set_back_buffer(uint64_t resource_interface_pointer) {
    com::detail::Resolved r;
    if (!com::detail::lookup_interface(resource_interface_pointer, &r) || r.iface != &kID3D12Resource.info) {
        return false;
    }
    auto* resource = static_cast<Resource*>(static_cast<IResourceHost*>(r.host));
    if (resource->desc().Dimension != ResourceDimension::Texture2D || !resource->has_gpu_texture()) {
        return false;
    }
    resource->mark_back_buffer();
    return true;
}

void Device::note_unsupported_copy(const std::string& message) {
    count_work(Work::CopiesSkipped);
    unsupported_copies_.fetch_add(1, std::memory_order_relaxed);
    note_bad_argument(message);
}

bool Device::upload_needs_conversion(uint32_t dxgi_format, pso::FormatUsage usage) const {
    const pso::TextureFormatMapping m =
        pso::map_texture_format(static_cast<pso::DxgiFormat>(dxgi_format), usage, bridge_->options().features);
    // A8_UNORM is converted on upload (widen_a8_rows).
    return m.supported() && !pso::has_depth_aspect(m.format) && !pso::has_stencil_aspect(m.format) &&
           (m.diagnostics & (pso::FormatDiag::NeedsCpuConversion | pso::FormatDiag::FeatureFallback)) != 0 &&
           static_cast<pso::DxgiFormat>(dxgi_format) != pso::DxgiFormat::A8_UNORM;
}

bool widen_a8_rows(const uint8_t* src, size_t src_size, uint32_t width, uint32_t rows, uint32_t slices,
                   uint32_t src_pitch, uint64_t slice_pitch, std::vector<uint8_t>* out, uint32_t* out_pitch) {
    const uint64_t pitch = align_up(uint64_t{width} * 4u, 256u);
    if (rows == 0 || slices == 0 ||
        uint64_t{slices - 1} * slice_pitch + uint64_t{rows - 1} * src_pitch + width > src_size) {
        return false;
    }
    out->assign(static_cast<size_t>(pitch * rows * slices), 0);
    for (uint32_t z = 0; z < slices; ++z) {
        for (uint32_t r = 0; r < rows; ++r) {
            pso::widen_a8_texels(pso::DxgiFormat::A8_UNORM, pso::WgpuTextureFormat::Rgba8Unorm,
                                 src + z * slice_pitch + uint64_t{r} * src_pitch, width,
                                 out->data() + (uint64_t{z} * rows + r) * pitch);
        }
    }
    *out_pitch = static_cast<uint32_t>(pitch);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Heap
// ---------------------------------------------------------------------------------------------

Heap::Heap(com::Ref<Device> device, const GuestHeapDesc& desc) : ChildBase(std::move(device)), desc_(desc) {
    cpu_visible_ = heap_cpu_visible(desc.Properties);
    const uint64_t size = align_up(std::max<uint64_t>(desc.SizeInBytes, 1), 64u << 10);
    if (cpu_visible_) {
        base_ = com::guest_memory().virtual_alloc(0, size, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        owns_guest_memory_ = base_ != 0;
    } else {
        base_ = device_->allocate_gpu_va(size);
    }
    device_->memory_heaps.fetch_add(1);
}

Heap::~Heap() {
    if (owns_guest_memory_) {
        com::guest_memory().release(base_);
    }
    device_->memory_heaps.fetch_sub(1);
}

// ---------------------------------------------------------------------------------------------
// Resource
// ---------------------------------------------------------------------------------------------

Resource::Resource(com::Ref<Device> device, const GuestResourceDesc& desc, Placement placement, uint32_t initial_state)
    : ChildBase(std::move(device)), desc_(desc), placement_(std::move(placement)), initial_state_(initial_state) {
    device_->resources.fetch_add(1);
}

void Resource::account_kind(GuestResKind kind, uint64_t bytes) {
    if (kind_accounted_) {
        return;
    }
    kind_accounted_ = true;
    kind_ = kind;
    kind_bytes_ = bytes;
    device_->note_resource_kind(kind, 1, static_cast<int64_t>(bytes));
}

Resource::~Resource() {
    if (kind_accounted_) {
        device_->note_resource_kind(kind_, -1, -static_cast<int64_t>(kind_bytes_));
    }
    if (id_ != 0) {
        count_work(Work::ResourcesDestroyed);
    }
    if (probe_registered_) {
        TextureProbe& p = texture_probe();
        std::lock_guard<std::mutex> lock(p.mutex);
        p.textures.erase(std::remove(p.textures.begin(), p.textures.end(), this), p.textures.end());
    }
    if (tracked_) {
        device_->untrack_cpu_buffer(this);
        device_->note_shadow_bytes(-static_cast<int64_t>(shadow_size_), -static_cast<int64_t>(shadow_resident_));
    }
    CommandEncoder destroy_enc;
    {
        std::unique_lock<std::mutex> evict_lock;
        if (evictable_placed_) evict_lock = device_->lock_texture_eviction();
        bool parked = false;
        if (gpu_texture_ && !is_buffer() && id_ != 0 && budget_bytes_ != 0 && gpu_texture_clear() &&
            (desc_.Flags & ResourceFlags::DenyShaderResource) == 0 && !device_->gpu_object_pending(id_)) {
            device_->state_bridge().advance_present_frame(device_->presents(), destroy_enc);
            if (!device_->state_bridge().is_resource_used_in_frame(id_) && !device_->state_bridge().is_resource_recorded(id_)) {
                bridge::TextureInfo ti{};
                const TextureBudgetStats tb = texture_budget().stats();
                const bool fit_small = budget_bytes_ <= kSmallTextureMaxBytes && (tb.budget_bytes == 0 || small_texture_pool().stats().parked_bytes + budget_bytes_ <= tb.budget_bytes / 10u);
                const bool fit_large = budget_bytes_ > kSmallTextureMaxBytes && (tb.budget_bytes == 0 || tb.used_bytes < tb.budget_bytes / 100u * kLargeTexturePoolBudgetPercent);
                TrackedTexture tt{};
                const bool ok_track = !texture_tracked_ || !device_->tracked_texture_info(id_, &tt) || (!tt.host_evicted && tt.host_floor == 0 && tt.host_saved_bytes == 0 && tt.recreate_submission == 0);
                if ((fit_small || fit_large) && ok_track && device_->state_bridge().texture_info(id_, &ti) &&
                    ti.sample_count == 1u && !ti.swapchain && !ti.render_target && !ti.depth_stencil &&
                    ((desc_.Flags & ResourceFlags::AllowUnorderedAccess) == 0 || ti.storage) && texture_pool_for(budget_bytes_).accepts(budget_bytes_)) {
                    const SmallTextureShape sh{reinterpret_cast<uintptr_t>(device_.get()), static_cast<uint32_t>(ti.format), ti.width, ti.height, ti.depth_or_array_size, ti.mip_levels, static_cast<uint8_t>(ti.dimension), ti.storage};
                    device_->state_bridge().unregister_resource(id_); device_->resource_states().unregister_resource(id_);
                    std::vector<uint32_t> pe; std::vector<uint64_t> peb;
                    if (texture_pool_for(budget_bytes_).release(sh, id_, budget_bytes_, &pe, &peb)) {
                        parked = true;
                        if (texture_tracked_) device_->untrack_guest_texture(id_, 0); else texture_budget().unregister_texture(id_);
                        budget_bytes_ = 0;
                        if (!pe.empty()) {
                            for (uint64_t b : peb) texture_budget().note_destroyed(b);
                            device_->state_bridge().unregister_resources(pe);
                            for (uint32_t eid : pe) device_->state_bridge().destroy_or_defer_resource(eid, destroy_enc);
                        }
                    }
                }
            }
        }
        if (!parked) {
            if (texture_tracked_) { device_->untrack_guest_texture(id_, budget_bytes_); budget_bytes_ = 0; }
            else {
                if (budget_bytes_ != 0) { texture_budget().note_destroyed(budget_bytes_); budget_bytes_ = 0; }
                if (id_ != 0 && !is_buffer()) texture_budget().unregister_texture(id_);
            }
            if (id_ != 0) {
                device_->state_bridge().unregister_resource(id_); device_->resource_states().unregister_resource(id_);
                if (is_buffer() || gpu_texture_) {
                    device_->state_bridge().advance_present_frame(device_->presents(), destroy_enc);
                    if (device_->state_bridge().is_resource_used_in_frame(id_) || device_->state_bridge().is_resource_recorded(id_)) device_->state_bridge().defer_destroy_resource(id_);
                    else if (!device_->release_deferred(id_)) device_->state_bridge().destroy_or_defer_resource(id_, destroy_enc);
                }
            }
        }
    }
    if (destroy_enc.size() != 0) {
        device_->submit(destroy_enc);
    }
    if (owned_guest_memory_ != 0) {
        com::guest_memory().release(owned_guest_memory_);
    }
    if (xmem_memory_ != nullptr) {
        pg6_xbox_XMemFree(xmem_memory_, kD3D12ResourceXMemAttributes);
    }
    device_->resources.fetch_sub(1);
}

uint64_t committed_memory_size(const GuestResourceDesc& d) {
    // The 64 KiB-block surface size where os/surface_blocks.h covers the resource, else the
    // size estimate (console layouts, including linear 0x100, use their GFX10 placement there).
    const DxgiFormatLayout l = dxgi_format_layout(d.Format);
    os::surface::Block64kLayout block{};
    if (d.Layout != gfx10::kConsoleLinearLayout && d.Dimension == ResourceDimension::Texture2D &&
        d.MipLevels <= 1 && d.DepthOrArraySize <= 1 &&
        d.SampleCount <= 1 && l.known && l.block_width == 1 && l.block_height == 1 && l.planes == 1 &&
        d.Width <= 0xFFFFFFFFull &&
        os::surface::block64k_layout_2d(static_cast<uint32_t>(d.Width), d.Height, l.block_bytes, &block)) {
        return block.size_bytes;
    }
    return resource_size_estimate(d);
}

uint32_t Resource::array_layers() const {
    return desc_.Dimension == ResourceDimension::Texture3D || is_buffer() ? 1u
                                                                          : std::max<uint32_t>(1, desc_.DepthOrArraySize);
}

uint32_t Resource::subresource_count() const {
    if (is_buffer()) {
        return 1;
    }
    const DxgiFormatLayout l = dxgi_format_layout(desc_.Format);
    return mips_ * array_layers() * (l.known ? l.planes : 1u);
}

bool Resource::initialize() {
    Device& dev = *device_;
    id_ = dev.allocate_id();
    if (is_buffer()) {
        const uint64_t size = desc_.Width;
        if (placement_.address != 0) {
            gpu_va_ = placement_.address;
            const uint64_t cpu = dev.cpu_address_for_gpu(placement_.address);
            // Inside an alias window or mirrored MEM_PHYSICAL reservation the CPU pages may be
            // mapped later (streaming): keep the CPU address; flush_shadow reads whatever is mapped
            // at each submission.
            if (cpu != placement_.address ||
                os::guest_window::runtime_range_host(cpu) != nullptr ||
                com::guest_to_host(cpu, static_cast<size_t>(size)) != nullptr) {
                cpu_va_ = cpu;
            } else {
                dev.note_bad_argument("resource at " + hex(placement_.address) +
                                      " is not guest memory: contents cannot be uploaded");
            }
        } else if (placement_.placed_heap) {
            gpu_va_ = placement_.placed_heap->base() + placement_.heap_offset;
            cpu_va_ = placement_.placed_heap->cpu_visible() ? gpu_va_ : 0;
        } else if (placement_.reserved || !heap_cpu_visible(placement_.heap)) {
            gpu_va_ = dev.allocate_gpu_va(size);
        } else {
            const uint64_t va = com::guest_memory().virtual_alloc(0, align_up(size, 64u << 10),
                                                                  os::kMemReserve | os::kMemCommit,
                                                                  os::PageProtect::ReadWrite);
            if (va == 0) {
                dev.note_bad_argument("out of guest memory for a " + std::to_string(size) + "-byte buffer");
                id_ = 0;
                return false;
            }
            owned_guest_memory_ = va;
            gpu_va_ = cpu_va_ = va;
        }
        // A small buffer is allocated with at least kSmallBufferPadding bytes: the title binds whole
        // 16-byte buffers (written by the GPU) as constant buffers to stages that declare uniform
        // blocks of up to a few KiB, and WebGPU needs the binding to cover the declared block. The
        // bytes past the guest's size are never written, so they stay zero (the zero-extension
        // WebGPU needs, not data; on the console the stage reads whatever memory follows).
        constexpr uint64_t kSmallBufferPadding = 4096;
        const uint64_t allocated = std::max<uint64_t>(align_up(size, 4), kSmallBufferPadding);
        account_kind(placement_.address != 0  ? GuestResKind::BufferAtAddress
                     : placement_.placed_heap ? (placement_.placed_heap->cpu_visible() ? GuestResKind::BufferPlacedCpuHeap
                                                                                      : GuestResKind::BufferPlacedGpuHeap)
                     : placement_.reserved    ? GuestResKind::BufferReserved
                     : heap_cpu_visible(placement_.heap) ? GuestResKind::BufferCommittedCpu
                                                         : GuestResKind::BufferCommittedGpu,
                     allocated);
        CommandEncoder enc;
        enc.create_buffer(id_,
                          GpuBufferUsage::Vertex | GpuBufferUsage::Index | GpuBufferUsage::Uniform |
                              GpuBufferUsage::Storage | GpuBufferUsage::Indirect | GpuBufferUsage::CopyDst |
                              GpuBufferUsage::CopySrc,
                          allocated);
        dev.defer_create(id_, enc);  // written before the first packet that uses it (G66)
        dev.state_bridge().register_buffer(id_, gpu_va_, size, allocated);
        if (cpu_va_ != 0) {
            // O36: no host memory yet (see shadow_chunks_): the chunks come with the first uploads.
            shadow_size_ = size;
            shadow_chunks_.resize(static_cast<size_t>((size + kShadowChunk - 1) / kShadowChunk));
            dev.note_shadow_bytes(static_cast<int64_t>(size), 0);
            dev.track_cpu_buffer(this);
            tracked_ = true;
        }
    } else {
        mips_ = desc_.MipLevels == 0 ? full_mip_count(desc_) : desc_.MipLevels;
        const bool depth = (desc_.Flags & ResourceFlags::AllowDepthStencil) != 0;
        const bool rt = (desc_.Flags & ResourceFlags::AllowRenderTarget) != 0;
        account_kind(depth ? GuestResKind::TextureDepth
                           : (rt ? GuestResKind::TextureRenderTarget : GuestResKind::TextureOther),
                     resource_size_estimate(desc_));
        if (rt && !depth && !placement_.placed_heap && !placement_.reserved && placement_.address == 0) {
            // The console's D3D12 allocates committed-resource memory with XMemAlloc, so a
            // title's XMem allocation hooks see it (and may place it in arenas of their own).
            // Only committed render targets for now: they are what the boot shows (other
            // resource kinds are left as they were until a title shows their accounting).
            const uint64_t size = committed_memory_size(desc_);
            xmem_memory_ = pg6_xbox_XMemAlloc(static_cast<size_t>(size), kD3D12ResourceXMemAttributes);
            if (xmem_memory_ == nullptr) {
                dev.note_bad_argument("XMemAlloc of " + std::to_string(size) + " bytes for a render target failed");
                id_ = 0;
                return false;
            }
        } else if (!depth && !placement_.placed_heap && !placement_.reserved && placement_.address == 0 &&
                   heap_cpu_visible(placement_.heap)) {
            const uint64_t size = align_up(std::max<uint64_t>(committed_memory_size(desc_), 1), 64u << 10);
            const uint64_t va = com::guest_memory().virtual_alloc(0, size, os::kMemReserve | os::kMemCommit,
                                                                  os::PageProtect::ReadWrite);
            if (va == 0) {
                dev.note_bad_argument("out of guest memory for a " + std::to_string(size) + "-byte texture");
                id_ = 0;
                return false;
            }
            owned_guest_memory_ = va;
        }
        // The texture's GPU VA is its memory (see the header comment).
        if (placement_.address != 0) {
            gpu_va_ = placement_.address;
            cpu_va_ = dev.cpu_address_for_gpu(gpu_va_);
        } else if (placement_.placed_heap) {
            gpu_va_ = placement_.placed_heap->base() + placement_.heap_offset;
            if (placement_.placed_heap->cpu_visible()) {
                cpu_va_ = gpu_va_;
            }
        } else if (xmem_memory_ != nullptr) {
            gpu_va_ = com::host_to_guest(xmem_memory_);
            cpu_va_ = dev.cpu_address_for_gpu(gpu_va_);
        } else if (owned_guest_memory_ != 0) {
            gpu_va_ = cpu_va_ = owned_guest_memory_;
        }
        if (gpu_va_ != 0 && xmem_memory_ == nullptr) {
            TextureProbe& p = texture_probe();
            std::lock_guard<std::mutex> lock(p.mutex);
            p.textures.push_back(this);
            probe_registered_ = true;
        }
        const uint32_t features = dev.state_bridge().options().features;
        const bool allow_uav = (desc_.Flags & ResourceFlags::AllowUnorderedAccess) != 0;
        const pso::FormatUsage usage = depth ? pso::FormatUsage::DepthStencil
                                             : (rt ? pso::FormatUsage::RenderTarget : pso::FormatUsage::Sampled);
        const pso::TextureFormatMapping m =
            pso::map_texture_format(static_cast<pso::DxgiFormat>(desc_.Format), usage, features);
        if (!m.supported()) {
            dev.note_bad_argument("texture format " + std::to_string(desc_.Format) +
                                  " has no WebGPU equivalent: resource created without a GPU texture");
        } else {
            GpuCreateTexture2Payload p{};
            p.id = id_;
            p.width = static_cast<uint32_t>(desc_.Width);
            p.height = std::max<uint32_t>(1, desc_.Height);
            p.depth_or_layers = std::max<uint32_t>(1, desc_.DepthOrArraySize);
            p.mip_levels = mips_;
            p.sample_count = pso::map_sample_count(desc_.SampleCount);
            p.dimension = static_cast<uint8_t>(desc_.Dimension == ResourceDimension::Texture1D
                                                   ? GpuTextureDimension::Dim1D
                                                   : (desc_.Dimension == ResourceDimension::Texture3D
                                                          ? GpuTextureDimension::Dim3D
                                                          : GpuTextureDimension::Dim2D));
            const pso::WgpuTextureFormat create_format =
                storage_base_format(m.format, allow_uav, p.sample_count, features);
            const bool can_store = allow_uav && p.sample_count == 1 && storage_capable(create_format, features);
            const bool can_render_uav = allow_uav && !can_store && p.sample_count == 1 &&
                                        p.dimension == static_cast<uint8_t>(GpuTextureDimension::Dim2D) &&
                                        renderable_uav_fallback(create_format, features);
            p.usage_flags = GpuTextureUsage::CopySrc | GpuTextureUsage::CopyDst;
            if ((desc_.Flags & ResourceFlags::DenyShaderResource) == 0 || can_render_uav) {
                p.usage_flags |= GpuTextureUsage::TextureBinding;
            }
            if ((rt || depth || can_render_uav) && p.dimension != static_cast<uint8_t>(GpuTextureDimension::Dim1D)) {
                p.usage_flags |= GpuTextureUsage::RenderAttachment;
            }
            if (allow_uav) {
                if (can_store) {
                    p.usage_flags |= GpuTextureUsage::StorageBinding;
                } else {
                    // WebGPU rejects the whole texture when STORAGE_BINDING is not allowed for its
                    // format; such a texture keeps its other usages (renderable 2D formats still
                    // fall back through a render-pass copy-out in state_bridge).
                    dev.note_bad_argument(std::string("UAV texture format ") + pso::texture_format_name(create_format) +
                                          " has no WebGPU storage binding: created without storage usage");
                }
            }
            p.format = static_cast<uint8_t>(create_format);
            // Views of a D3D12 resource may switch between the sRGB and the linear format (an
            // _SRGB texture rendered through a UNORM RTV, and the reverse): list the sibling.
            if (const pso::WgpuTextureFormat sibling = pso::srgb_sibling(create_format);
                sibling != pso::WgpuTextureFormat::Undefined) {
                p.view_format_count = 1;
                p.view_formats[0] = static_cast<uint8_t>(sibling);
            }
            CommandEncoder enc;
            enc.emit_packet(GpuOpcode::CreateTexture2, &p, sizeof(p));
            dev.defer_create(id_, enc);  // written before the first packet that uses it (G66)
            gpu_texture_ = true;
            // The address its descriptor words carry (descriptor_words.h): its GPU VA, or for a
            // texture without memory a range of the device's fake GPU VA space.
            descriptor_va_ = gpu_va_ != 0 ? gpu_va_
                                          : dev.allocate_gpu_va(std::max<uint64_t>(committed_memory_size(desc_), 1));
            bridge::TextureInfo info;
            info.format = static_cast<pso::DxgiFormat>(desc_.Format);
            info.width = p.width;
            info.height = p.height;
            info.depth_or_array_size = p.depth_or_layers;
            info.mip_levels = mips_;
            info.sample_count = p.sample_count;
            info.dimension = static_cast<GpuTextureDimension>(p.dimension);
            info.gpu_va = descriptor_va_;
            info.layout = desc_.Layout;
            info.storage = (p.usage_flags & GpuTextureUsage::StorageBinding) != 0;
            info.render_target = rt || can_render_uav;
            info.depth_stencil = depth || bridge::is_depth_stencil_dxgi_format(info.format);
            info.created_format = create_format;
            const DxgiFormatLayout bl = dxgi_format_layout(desc_.Format);
            const DxgiFormatLayout host_bl = wgpu_format_block_layout(create_format);
            const DxgiFormatLayout& budget_bl = (host_bl.known && host_bl.block_bytes != 0) ? host_bl : bl;
            bool evictable_placed = false;
            if (budget_bl.known && budget_bl.block_bytes != 0) {
                const bool is3d = desc_.Dimension == ResourceDimension::Texture3D;
                const uint64_t samples = std::max<uint64_t>(p.sample_count, 1u);
                budget_bytes_ = texture_chain_bytes(p.width, p.height, is3d ? p.depth_or_layers : 1u, mips_,
                                                    budget_bl.block_width, budget_bl.block_height,
                                                    budget_bl.block_bytes, 0u, is3d ? 1u : p.depth_or_layers) *
                                samples;
                // Cold read-only guest-VA-backed textures (> 64 KiB) can be losslessly evicted from
                // host VRAM under budget pressure and transparently re-materialized at 100% full
                // resolution from guest virtual memory on their next bind (#2419, #663).
                evictable_placed =
                    gpu_va_ != 0 && gpu_va_ < Device::kFakeGpuVaBase && !rt && !depth && !allow_uav &&
                    !back_buffer_.load() && !info.depth_stencil && !info.render_target && !info.storage &&
                    (p.usage_flags & (GpuTextureUsage::RenderAttachment | GpuTextureUsage::StorageBinding)) == 0 &&
                    p.sample_count == 1u && bl.known && bl.planes == 1u && budget_bytes_ > kSmallTextureMaxBytes;
            }
            if (gpu_va_ != 0 && gpu_va_ < Device::kFakeGpuVaBase) {
                TrackedTexture tt{};
                tt.resource_id = id_;
                tt.streamable = placement_.reserved;
                tt.gpu_va = gpu_va_;
                tt.dxgi_format = desc_.Format;
                tt.width = p.width;
                tt.height = p.height;
                tt.depth = p.depth_or_layers;
                tt.mip_levels = mips_;
                tt.layout = desc_.Layout;
                tt.dimension = desc_.Dimension;
                tt.sample_count = p.sample_count;
                if (p.dimension == static_cast<uint8_t>(GpuTextureDimension::Dim2D) && p.depth_or_layers == 1u &&
                    p.sample_count == 1u && mips_ > 1u && bl.known && bl.block_width > 1u &&
                    budget_bytes_ > kSmallTextureMaxBytes &&
                    (p.usage_flags & (GpuTextureUsage::RenderAttachment | GpuTextureUsage::StorageBinding)) == 0) {
                    tt.has_create = true;  // the host allocation may be replaced at a capped size
                    tt.create = p;
                }
                if (evictable_placed) {
                    tt.evictable_placed = true;
                    tt.create = p;
                }
                dev.track_guest_texture(tt);
                texture_tracked_ = true;
                evictable_placed_ = evictable_placed;
            }
            if (budget_bytes_ != 0) {
                // Not resident while the create packet is held: never-used textures cost no host memory.
                // Register before publishing to state_bridge() so concurrent materialization always
                // finds this id in texture_budget() and tracked_textures_.
                texture_budget().register_texture(id_, budget_bytes_, dev.present_epoch(),
                                                  /*pinned=*/rt || depth || can_render_uav || back_buffer_.load(),
                                                  /*evictable=*/evictable_placed,
                                                  /*resident=*/!dev.gpu_object_pending(id_));
                texture_budget().note_created(budget_bytes_);
            }
            dev.state_bridge().register_texture(id_, info);
            va_watch::note_texture(descriptor_va_, committed_memory_size(desc_), p.width, p.height, desc_.Format, id_);
            if (budget_bytes_ != 0 && !dev.gpu_object_pending(id_)) {
                dev.reclaim_texture_budget_for_created(id_);
            }
        }
    }
    d3d::ResourceStateDesc sd;
    sd.subresource_count = subresource_count();
    sd.initial_state = initial_state_;
    sd.implicit_promotion = is_buffer() || (desc_.Flags & ResourceFlags::AllowSimultaneousAccess) != 0;
    dev.resource_states().register_resource(id_, sd);
    count_work(Work::ResourcesCreated);
    return true;
}

TextureProbeTotals probe_texture_contents(size_t budget) {
    constexpr uint64_t kProbeBytes = 64u << 10;
    TextureProbe& p = texture_probe();
    std::lock_guard<std::mutex> lock(p.mutex);
    for (size_t n = 0; n < budget && !p.textures.empty(); ++n) {
        p.cursor %= p.textures.size();
        Resource* r = p.textures[p.cursor++];
        if (r->probe_seen_data_) {
            continue;
        }
        const uint64_t len = std::min<uint64_t>(kProbeBytes, std::max<uint64_t>(1, resource_size_estimate(r->desc_)));
        // GPU-window addresses read their bytes from the CPU window (Device::register_gpu_alias).
        const uint64_t cpu = r->device_->cpu_address_for_gpu(r->gpu_va_);
        const com::GuestRangeView view(cpu, static_cast<size_t>(len));
        const uint8_t* bytes = view.data();
        if (bytes == nullptr || all_zero_bytes(bytes, static_cast<size_t>(len))) {
            continue;
        }
        r->probe_seen_data_ = true;
        ++p.with_data;
        if (p.with_data <= 64) {  // the log names resource textures; view-only ones are counted only
            const GuestResourceDesc& d = r->desc_;
            char line[256];
            std::snprintf(line, sizeof(line),
                          "d3d12_xs: texture data written directly: format %u, %" PRIu64 "x%ux%u, %u mip(s), "
                          "layout 0x%x, flags 0x%x, dimension %u (texture %u of %zu registered)",
                          d.Format, d.Width, d.Height, static_cast<unsigned>(d.DepthOrArraySize), r->mips_,
                          d.Layout, d.Flags, d.Dimension, static_cast<unsigned>(p.with_data), p.textures.size());
            os::log(line);
        }
    }
    for (size_t n = 0; n < budget && !p.views.empty(); ++n) {
        p.view_cursor %= p.views.size();
        ViewProbe& v = p.views[p.view_cursor++];
        if (v.seen_data) {
            continue;
        }
        const com::GuestRangeView view(v.cpu, static_cast<size_t>(v.len));
        const uint8_t* bytes = view.data();
        if (bytes == nullptr || all_zero_bytes(bytes, static_cast<size_t>(v.len))) {
            continue;
        }
        v.seen_data = true;
        ++p.views_with_data;
    }
    TextureProbeTotals t;
    t.views_registered = p.views.size();
    t.views_with_data = p.views_with_data;
    t.registered = p.textures.size() + t.views_registered;
    t.with_data = p.with_data + t.views_with_data;
    return t;
}

void register_view_texture_probe(uint64_t cpu_address, uint64_t size) {
    if (cpu_address == 0) {
        return;
    }
    TextureProbe& p = texture_probe();
    std::lock_guard<std::mutex> lock(p.mutex);
    // O36: one probe per address (an evicted-and-recreated texture reuses it), and the table is capped.
    for (ViewProbe& existing : p.views) {
        if (existing.cpu == cpu_address) {
            return;
        }
    }
    constexpr size_t kMaxViewProbes = 4096;
    if (p.views.size() >= kMaxViewProbes) {
        const size_t drop = kMaxViewProbes / 4;
        for (size_t i = 0; i < drop; ++i) {
            if (p.views[i].seen_data && p.views_with_data > 0) {
                --p.views_with_data;
            }
        }
        p.views.erase(p.views.begin(), p.views.begin() + static_cast<std::ptrdiff_t>(drop));
        p.view_cursor = 0;
    }
    p.views.push_back(ViewProbe{cpu_address, std::min<uint64_t>(64u << 10, std::max<uint64_t>(1, size)), false});
}

void Resource::mark_back_buffer() {
    bridge::TextureInfo info;
    info.format = static_cast<pso::DxgiFormat>(desc_.Format);
    info.width = static_cast<uint32_t>(desc_.Width);
    info.height = std::max<uint32_t>(1, desc_.Height);
    info.depth_or_array_size = 1;
    info.mip_levels = mips_;
    info.sample_count = 1;
    info.dimension = GpuTextureDimension::Dim2D;
    info.swapchain = true;
    info.gpu_va = descriptor_va_;
    device_->state_bridge().register_texture(id_, info);
    back_buffer_.store(true);
    texture_budget().set_texture_pinned(id_, true);
}

bool Resource::shadow_same(uint64_t off, const uint8_t* live, uint64_t n) const {
    const uint8_t* chunk = shadow_chunks_[static_cast<size_t>(off / kShadowChunk)].get();
    if (chunk == nullptr) {
        return all_zero_bytes(live, static_cast<size_t>(n));
    }
    return same_bytes(chunk + off % kShadowChunk, live, static_cast<size_t>(n));
}

void Resource::shadow_store(uint64_t off, const uint8_t* src, uint64_t n) {
    const os::HostAllocTagScope alloc_tag(os::HostAllocTag::GuestShadow);
    while (n != 0) {
        const size_t index = static_cast<size_t>(off / kShadowChunk);
        const uint64_t in_chunk = off % kShadowChunk;
        const uint64_t take = std::min(n, kShadowChunk - in_chunk);
        std::unique_ptr<uint8_t[]>& chunk = shadow_chunks_[index];
        if (chunk == nullptr && !all_zero_bytes(src, static_cast<size_t>(take))) {
            const uint64_t chunk_bytes = std::min(kShadowChunk, shadow_size_ - index * kShadowChunk);
            chunk = std::make_unique<uint8_t[]>(static_cast<size_t>(chunk_bytes));  // zeroed
            shadow_resident_ += chunk_bytes;
            device_->note_shadow_bytes(0, static_cast<int64_t>(chunk_bytes));
        }
        if (chunk != nullptr) {
            std::memcpy(chunk.get() + in_chunk, src, static_cast<size_t>(take));
        }
        off += take;
        src += take;
        n -= take;
    }
}

uint64_t Resource::flush_shadow(CommandEncoder& encoder, os::guest_window::MarkPass* marks) {
    if (cpu_va_ == 0 || shadow_size_ == 0) {
        return 0;
    }
    const uint64_t size = shadow_size_;
    const size_t num_pages = static_cast<size_t>((size + kShadowPage - 1) / kShadowPage);
    const bool verify_marks = os::guest_window::write_marks_verified();
    // Held for the whole compare / upload-copy below so a concurrent decommit cannot fault it.
    const com::GuestRangeView view(cpu_va_, static_cast<size_t>(size));
    const uint8_t* live = view.data();
    upload_diff::FlushShadowScratchGuard scratch_guard(upload_diff::thread_flush_shadow_scratch());
    std::vector<uint8_t>& copy = scratch_guard.scratch.copy;
    std::vector<uint32_t>& dirty_page_indices = scratch_guard.scratch.dirty_page_indices;
    std::vector<uint64_t>& slots = scratch_guard.scratch.slots;
    std::vector<uint64_t>& written = scratch_guard.scratch.written;
    std::vector<uint8_t>& differs = scratch_guard.scratch.differs;
    std::vector<uint8_t>& run_bytes = scratch_guard.scratch.run_bytes;
    std::vector<upload_diff::DirtySpan>& dirty_spans = scratch_guard.scratch.dirty_spans;
    std::vector<upload_diff::DirtySpan>& page_spans = scratch_guard.scratch.page_spans;
    bool used_copy = false;
    bool has_candidates = false;
    bool window_candidates = false;
    bool window_prepared = false;
    auto shadow_page_ptr = [&](uint64_t page_off) -> const uint8_t* {
        const uint8_t* chunk = shadow_chunks_[static_cast<size_t>(page_off / kShadowChunk)].get();
        return chunk != nullptr ? (chunk + (page_off % kShadowChunk)) : nullptr;
    };
    auto finalize_dirty_pages = [&] {
        if (dirty_page_indices.size() > 1) {
            std::sort(dirty_page_indices.begin(), dirty_page_indices.end());
            dirty_page_indices.erase(std::unique(dirty_page_indices.begin(), dirty_page_indices.end()),
                                     dirty_page_indices.end());
        }
    };
    auto prepare_window = [&] {
        window_prepared = true;
        slots.clear();
        const bool marked = marks != nullptr ? marks->take(cpu_va_, static_cast<size_t>(size), &slots)
                                             : os::guest_window::take_written(cpu_va_, static_cast<size_t>(size), &slots);
        if (marked && window_marked_) {
            has_candidates = true;
            window_candidates = true;
            dirty_page_indices.clear();
            for (uint64_t off : slots) {
                const uint64_t slot_end = ((cpu_va_ + off) | (os::guest_window::kSlotBytes - 1)) + 1 - cpu_va_;
                const uint64_t hi = std::min<uint64_t>(size, slot_end);
                for (uint64_t page = off / kShadowPage * kShadowPage; page < hi; page += kShadowPage) {
                    const size_t pi = static_cast<size_t>(page / kShadowPage);
                    if (pi < num_pages) {
                        dirty_page_indices.push_back(static_cast<uint32_t>(pi));
                    }
                }
            }
            finalize_dirty_pages();
        }
        window_marked_ = marked;
    };
    if (live == nullptr && window_marked_ && !verify_marks && marks != nullptr &&
        marks->at_most_half_marked(cpu_va_, static_cast<size_t>(size))) {
        prepare_window();
        if (window_candidates && !verify_marks && dirty_page_indices.size() < num_pages) {
            write_tracked_ = false;
            tracked_host_ = 0;
            if (dirty_page_indices.empty()) {
                device_->note_shadow_compared(0);
                count_work(Work::ShadowComparedBytes, 0);
                return 0;
            }
            // Compare each candidate page in place on the stack and stage only coalesced dirty
            // sub-ranges (capped at kMaxWriteChunk), avoiding both full-buffer staging allocations
            // (#2153 / #2182) and whole-4 KiB-page upload amplification (#2419).
            uint64_t compared = 0;
            uint64_t uploaded = 0;
            uint64_t run_start = 0;
            uint64_t run_end = 0;
            bool in_run = false;
            run_bytes.clear();
            auto emit_run = [&] {
                if (!in_run) {
                    return;
                }
                const uint64_t len = run_end - run_start;
                if (va_watch::active()) [[unlikely]] {
                    va_watch::touch("upload (CPU-visible buffer flush)", gpu_va_ + run_start, len,
                                    "buffer id " + std::to_string(id_));
                }
                for (uint64_t off = 0; off < len; off += kMaxWriteChunk) {
                    const uint64_t n = std::min(kMaxWriteChunk, len - off);
                    count_work(Work::BufferUploads);
                    encoder.write_buffer(id_, static_cast<uint32_t>(run_start + off), run_bytes.data() + off,
                                         static_cast<uint32_t>(n));
                    device_->state_bridge().note_buffer_upload(id_, run_start + off, run_bytes.data() + off, n,
                                                               encoder);
                    shadow_store(run_start + off, run_bytes.data() + off, n);
                    uploaded += n;
                }
                run_bytes.clear();
                in_run = false;
            };
            uint8_t page_buf[kShadowPage];
            for (uint32_t pi : dirty_page_indices) {
                const uint64_t off = static_cast<uint64_t>(pi) * kShadowPage;
                const uint64_t n = std::min(kShadowPage, size - off);
                compared += n;
                const uint8_t* old_page = shadow_page_ptr(off);
                if (old_page != nullptr) {
                    std::memcpy(page_buf, old_page, static_cast<size_t>(n));
                } else {
                    std::memset(page_buf, 0, static_cast<size_t>(n));
                }
                // Unreadable pages retain the prior shadow, including any readable prefix.
                com::read_guest(cpu_va_ + off, page_buf, static_cast<size_t>(n));
                if (shadow_same(off, page_buf, n)) {
                    continue;
                }
                page_spans.clear();
                upload_diff::append_dirty_spans(off, old_page, page_buf, static_cast<size_t>(n), size,
                                                upload_diff::kDefaultGapMergeBytes, &page_spans);
                for (const upload_diff::DirtySpan& sp : page_spans) {
                    const size_t local_off = static_cast<size_t>(sp.offset - off);
                    const size_t local_len = static_cast<size_t>(sp.length);
                    if (in_run && run_end == sp.offset && run_bytes.size() + local_len <= kMaxWriteChunk) {
                        run_bytes.insert(run_bytes.end(), page_buf + local_off, page_buf + local_off + local_len);
                        run_end += sp.length;
                        continue;
                    }
                    emit_run();
                    run_start = sp.offset;
                    run_end = sp.offset + sp.length;
                    in_run = true;
                    run_bytes.assign(page_buf + local_off, page_buf + local_off + local_len);
                }
            }
            emit_run();
            device_->note_shadow_compared(compared);
            count_work(Work::ShadowComparedBytes, compared);
            if (uploaded != 0) {
                device_->note_upload(uploaded);
            }
            return uploaded;
        }
    }
    if (live == nullptr) {
        // Not mapped in one piece (e.g. an alias-window buffer whose pages are mapped one by one):
        // unreadable pages keep their shadow contents, i.e. count as unchanged.
        used_copy = true;
        copy.assign(static_cast<size_t>(size), 0);
        for (size_t i = 0; i < shadow_chunks_.size(); ++i) {
            if (shadow_chunks_[i] != nullptr) {
                const uint64_t off = i * kShadowChunk;
                std::memcpy(copy.data() + off, shadow_chunks_[i].get(),
                            static_cast<size_t>(std::min(kShadowChunk, size - off)));
            }
        }
        if (!com::read_guest(cpu_va_, copy.data(), copy.size())) {
            for (uint64_t page = 0; page < size; page += kShadowPage) {
                const uint64_t n = std::min(kShadowPage, size - page);
                com::read_guest(cpu_va_ + page, copy.data() + page, static_cast<size_t>(n));
            }
        }
        live = copy.data();
    }
    // Written pages since the previous flush (where the arena tracks writes): only those can differ
    // from the shadow. The tracking is reset before the comparison, so a write racing with it is
    // reported again at the next flush.
    written.clear();
    const bool tracked = !used_copy && os::take_written_pages(live, size, &write_cursor_, &written);
    const uint64_t skew = reinterpret_cast<uintptr_t>(live) & (os::kWrittenPageSize - 1);
    if (tracked && write_tracked_) {
        has_candidates = true;
        dirty_page_indices.clear();
        if (!written.empty()) {
            dirty_page_indices.reserve(written.size() * (skew != 0 ? size_t{2} : size_t{1}));
            for (uint64_t off : written) {
                const uint64_t lo = off > skew ? off - skew : 0;
                const uint64_t hi = std::min<uint64_t>(size, off + os::kWrittenPageSize - skew);
                for (uint64_t page = lo / kShadowPage * kShadowPage; page < hi; page += kShadowPage) {
                    const size_t pi = static_cast<size_t>(page / kShadowPage);
                    if (pi < num_pages) {
                        dirty_page_indices.push_back(static_cast<uint32_t>(pi));
                    }
                }
            }
            finalize_dirty_pages();
        }
    }
    write_tracked_ = tracked;
    tracked_host_ = tracked ? reinterpret_cast<uintptr_t>(live) : 0;
    // A fragmented view already took the shared marks before staging its candidate pages.
    if (!tracked && !window_prepared && os::guest_window::translated(cpu_va_)) {
        prepare_window();
    }
    // Verification: compare the unmarked pages too and count changes found there (a writer that
    // did not mark); such a page is uploaded all the same.
    const bool verify = window_candidates && verify_marks;
    uint64_t uploaded = 0;
    auto emit = [&](uint64_t begin, uint64_t end) {
        if (va_watch::active()) [[unlikely]] {
            va_watch::touch("upload (CPU-visible buffer flush)", gpu_va_ + begin, end - begin,
                            "buffer id " + std::to_string(id_));
        }
        for (uint64_t off = begin; off < end; off += kMaxWriteChunk) {
            const uint64_t n = std::min(kMaxWriteChunk, end - off);
            count_work(Work::BufferUploads);
            encoder.write_buffer(id_, static_cast<uint32_t>(off), live + off, static_cast<uint32_t>(n));
            device_->state_bridge().note_buffer_upload(id_, off, live + off, n, encoder);
            shadow_store(off, live + off, n);
            uploaded += n;
        }
    };
    dirty_spans.clear();
    if (has_candidates && !verify) {
        // O(dirty_pages): iterate only the sorted unique candidate pages directly instead of
        // scanning a full bitmap across every page of the buffer, emitting coalesced dirty sub-ranges.
        uint64_t compared = 0;
        for (uint32_t pi : dirty_page_indices) {
            const uint64_t page = static_cast<uint64_t>(pi) * kShadowPage;
            const uint64_t n = std::min(kShadowPage, size - page);
            compared += n;
            if (shadow_same(page, live + page, n)) {
                continue;
            }
            upload_diff::append_dirty_spans(page, shadow_page_ptr(page), live + page, static_cast<size_t>(n), size,
                                            upload_diff::kDefaultGapMergeBytes, &dirty_spans);
        }
        for (const upload_diff::DirtySpan& sp : dirty_spans) {
            emit(sp.offset, sp.offset + sp.length);
        }
        device_->note_shadow_compared(compared);
        count_work(Work::ShadowComparedBytes, compared);
        if (uploaded != 0) {
            device_->note_upload(uploaded);
        }
        return uploaded;
    }
    // Every page is compared here (no candidates, or verification): the bulk of the work when the
    // buffer has no write tracking (R40: split across helper threads, compare_pages).
    compare_pages(num_pages, size,
                  [&](size_t i) {
                      const uint64_t page = static_cast<uint64_t>(i) * kShadowPage;
                      return shadow_same(page, live + page, std::min(kShadowPage, size - page));
                  },
                  &differs);
    device_->note_shadow_compared(size);
    count_work(Work::ShadowComparedBytes, size);
    count_work(Work::ShadowFullCompares);
    count_work(Work::ShadowFullCompareBytes, size);
    size_t dirty_cursor = 0;
    for (uint64_t page = 0; page < size; page += kShadowPage) {
        const size_t pi = static_cast<size_t>(page / kShadowPage);
        bool listed = !has_candidates;
        if (has_candidates) {
            while (dirty_cursor < dirty_page_indices.size() &&
                   static_cast<size_t>(dirty_page_indices[dirty_cursor]) < pi) {
                ++dirty_cursor;
            }
            listed = dirty_cursor < dirty_page_indices.size() &&
                     static_cast<size_t>(dirty_page_indices[dirty_cursor]) == pi;
        }
        const bool changed = differs[pi] != 0;
        if (changed && !listed && !os::guest_window::write_marked(cpu_va_ + page)) {
            // (A slot marked by now was written while this flush compared: not missed, and its
            // mark reports it again.)
            os::guest_window::note_verify_miss(cpu_va_ + page);
        }
        if (changed) {
            const uint64_t n = std::min(kShadowPage, size - page);
            upload_diff::append_dirty_spans(page, shadow_page_ptr(page), live + page, static_cast<size_t>(n), size,
                                            upload_diff::kDefaultGapMergeBytes, &dirty_spans);
        }
    }
    for (const upload_diff::DirtySpan& sp : dirty_spans) {
        emit(sp.offset, sp.offset + sp.length);
    }
    if (uploaded != 0) {
        device_->note_upload(uploaded);
    }
    return uploaded;
}

HResult Resource::Map(uint32_t subresource, uint64_t, OutPtr data) {
    // Textures: on the console a texture's memory is ordinary CPU-addressable memory, and Map of
    // subresource 0 returns its base. Titles add the subresource offsets they take from the XG
    // layout themselves and write texels in that layout; the dirty-tracked texture-memory upload
    // (sync_bound_texture_memory) carries those writes to the GPU. Other subresources are refused
    // and reported rather than guessed.
    if (!is_buffer() && cpu_va_ != 0 && subresource != 0) {
        device_->note_bad_argument("ID3D12Resource::Map of texture subresource " + std::to_string(subresource) +
                                   " (id " + std::to_string(id_) + "): only subresource 0 is mapped");
        if (data) {
            data.write(0);
        }
        return kEInvalidArg;
    }
    if (cpu_va_ == 0 || subresource != 0) {
        device_->note_bad_argument("ID3D12Resource::Map on a resource without CPU access (id " + std::to_string(id_) +
                                   ")");
        if (data) {
            data.write(0);
        }
        return kEInvalidArg;
    }
    if (data) {
        data.write(cpu_va_);
    }
    return kSOk;
}

void Resource::Unmap(uint32_t, uint64_t) {
    // Nothing to do: CPU-visible buffers are compared with their shadow at ExecuteCommandLists.
}

HResult Resource::WriteToSubresource(com::CallContext& ctx) {
    // (DstSubresource, pDstBox, pSrcData, SrcRowPitch, SrcDepthPitch)
    const uint32_t sub = static_cast<uint32_t>(ctx.int_arg(1));
    const uint64_t box_va = ctx.int_arg(2);
    const uint64_t src = ctx.int_arg(3);
    const uint32_t row_pitch = static_cast<uint32_t>(ctx.int_arg(4));
    const uint32_t depth_pitch = static_cast<uint32_t>(ctx.int_arg(5));
    if (is_buffer() || !gpu_texture_ || sub >= subresource_count() || src == 0) {
        device_->note_bad_argument("WriteToSubresource: unsupported target or arguments");
        return kEInvalidArg;
    }
    const uint32_t mip = sub % mips_;
    const uint32_t layer = (sub / mips_) % array_layers();
    uint32_t host_mip = mip;
    if (!device_->state_bridge().translate_host_mip(id_, &host_mip)) {
        return kSOk;  // a level the capped host texture lacks (gpu/texture_budget.h): lower resolution
    }
    const uint32_t w = std::max<uint32_t>(1, static_cast<uint32_t>(desc_.Width >> mip));
    const uint32_t h = std::max<uint32_t>(1, desc_.Height >> mip);
    const uint32_t d = desc_.Dimension == ResourceDimension::Texture3D ? std::max<uint32_t>(1, desc_.DepthOrArraySize >> mip) : 1u;
    GuestBox box{0, 0, 0, w, h, d};
    if (box_va != 0 && !com::read_guest(box_va, box)) {
        device_->note_bad_argument("WriteToSubresource: unreadable box");
        return kEInvalidArg;
    }
    const bool depth = (desc_.Flags & ResourceFlags::AllowDepthStencil) != 0;
    const bool rt = (desc_.Flags & ResourceFlags::AllowRenderTarget) != 0;
    const pso::FormatUsage usage = depth ? pso::FormatUsage::DepthStencil
                                         : (rt ? pso::FormatUsage::RenderTarget : pso::FormatUsage::Sampled);
    const pso::TextureFormatMapping mapped =
        pso::map_texture_format(static_cast<pso::DxgiFormat>(desc_.Format), usage, device_->state_bridge().options().features);
    const CpuWidenSpec widen_spec =
        mapped.supported() ? cpu_widen_spec(static_cast<pso::DxgiFormat>(desc_.Format), mapped.format) : CpuWidenSpec{};
    if (widen_spec.src_bpp == 0 && device_->upload_needs_conversion(desc_.Format, usage)) {
        device_->note_unsupported_copy("WriteToSubresource: DXGI format " + std::to_string(desc_.Format) +
                                       " needs CPU conversion for its WebGPU format (not implemented); skipped");
        return kSOk;
    }
    if (va_watch::active()) [[unlikely]] {
        va_watch_resource("upload (WriteToSubresource)", this, "subresource " + std::to_string(sub));
    }
    const DxgiFormatLayout l = dxgi_format_layout(desc_.Format);
    const uint32_t raw_bw = std::max<uint32_t>(1, box.right - box.left);
    const uint32_t raw_bh = std::max<uint32_t>(1, box.bottom - box.top);
    const uint32_t bd = std::max<uint32_t>(1, box.back - box.front);
    // WebGPU requires block-compressed copySize and origin to be multiples of the block dimensions
    // (small mips like 2x2 / 1x1 use their 4x4 physical block size).
    const uint32_t bw = l.block_width > 1 ? static_cast<uint32_t>(align_up(raw_bw, l.block_width)) : raw_bw;
    const uint32_t bh = l.block_height > 1 ? static_cast<uint32_t>(align_up(raw_bh, l.block_height)) : raw_bh;
    const uint32_t origin_x = l.block_width > 1 ? (box.left / l.block_width) * l.block_width : box.left;
    const uint32_t origin_y = l.block_height > 1 ? (box.top / l.block_height) * l.block_height : box.top;
    const uint32_t rows = (bh + l.block_height - 1) / l.block_height;
    const uint64_t len = uint64_t{depth_pitch} * (bd - 1) + uint64_t{row_pitch} * rows;
    std::vector<uint8_t> bytes(static_cast<size_t>(len));
    if (!com::read_guest(src, bytes.data(), bytes.size())) {
        device_->note_bad_argument("WriteToSubresource: unreadable source");
        return kEInvalidArg;
    }
    CommandEncoder enc;
    const bool is3d = desc_.Dimension == ResourceDimension::Texture3D;
    // WriteToSubresource uploads directly from caller memory rather than the texture's gpu_va_:
    // mark as a copy destination so lossless LRU eviction never drops its contents.
    device_->note_texture_copy_destination(id_);
    count_work(Work::TextureUploads);
    if (widen_spec.src_bpp != 0) {
        std::vector<uint8_t> wide;
        uint32_t pitch = 0;
        if (!widen_promoted_rows(static_cast<pso::DxgiFormat>(desc_.Format), mapped.format, bytes.data(), bytes.size(),
                                 bw, rows, bd, row_pitch, depth_pitch, &wide, &pitch)) {
            device_->note_bad_argument("WriteToSubresource: widened source smaller than its box");
            return kEInvalidArg;
        }
        enc.write_texture(id_, host_mip, origin_x, origin_y, is3d ? box.front : layer, bw, bh, bd, pitch, rows,
                          wide.data(), static_cast<uint32_t>(wide.size()));
        device_->submit(enc);
        device_->note_upload(wide.size());
        device_->note_texture_upload();
        return kSOk;
    }
    enc.write_texture(id_, host_mip, origin_x, origin_y, is3d ? box.front : layer, bw, bh, bd, row_pitch,
                      (depth_pitch != 0 && row_pitch != 0) ? depth_pitch / row_pitch : rows, bytes.data(),
                      static_cast<uint32_t>(len));
    device_->submit(enc);
    device_->note_upload(len);
    device_->note_texture_upload();
    return kSOk;
}

HResult Resource::ReadFromSubresource(com::CallContext&) {
    device_->note_unsupported_copy("ReadFromSubresource: GPU -> CPU readback has no packet");
    return kENotImpl;
}

HResult Resource::GetHeapProperties(GuestPtr<GuestHeapProperties> properties, GuestPtr<uint32_t> flags) {
    if (placement_.reserved) {
        return kEInvalidArg;  // D3D12: reserved resources have no heap
    }
    GuestHeapProperties p = placement_.placed_heap ? placement_.placed_heap->desc().Properties : placement_.heap;
    if (properties) {
        properties.write(p);
    }
    if (flags) {
        flags.write(placement_.placed_heap ? placement_.placed_heap->desc().Flags : placement_.heap_flags);
    }
    return kSOk;
}

ResourceDesc1Result Resource::GetDesc1() {
    ResourceDesc1Result r{};
    std::memcpy(r.bytes, &desc_, 52);  // the shared D3D12_RESOURCE_DESC prefix; mip region 0
    return r;
}

// ---------------------------------------------------------------------------------------------
// Device: resources, heaps
// ---------------------------------------------------------------------------------------------

namespace {
// Xbox: a texture's layout field may also hold 0x100 | an XG swizzle mode. The executable builds
// 0x100, 0x102, 0x10A and 0x100 | a per-texture mode byte itself, and XGSuggestSwizzleMode writes
// into that field (kXgDefaultSwizzleMode). The guest layer keeps no CPU image of textures, so the
// mode does not change what is created; it is accepted, not interpreted.
bool xbox_swizzle_layout(uint32_t layout) { return (layout & ~0xFFu) == 0x100u; }

bool validate_desc(Device& dev, const GuestResourceDesc& d) {
    const bool layout_ok =
        d.Layout <= 3 || (d.Dimension != ResourceDimension::Buffer && xbox_swizzle_layout(d.Layout));
    if (d.Dimension < ResourceDimension::Buffer || d.Dimension > ResourceDimension::Texture3D || d.Width == 0 ||
        !layout_ok) {
        dev.note_bad_argument("invalid resource description (dimension " + std::to_string(d.Dimension) + ", width " +
                              std::to_string(d.Width) + ", layout " + std::to_string(d.Layout) + ")");
        return false;
    }
    if (d.Dimension == ResourceDimension::Buffer && (d.Format != 0 || d.Height > 1)) {
        dev.note_bad_argument("invalid buffer description (format " + std::to_string(d.Format) + ")");
        return false;
    }
    if (d.Dimension != ResourceDimension::Buffer &&
        (d.Width > 0x10000 || d.Height == 0 || d.DepthOrArraySize == 0 || !dxgi_format_layout(d.Format).known)) {
        dev.note_bad_argument("invalid texture description (" + std::to_string(d.Width) + "x" +
                              std::to_string(d.Height) + "x" + std::to_string(d.DepthOrArraySize) + ", format " +
                              std::to_string(d.Format) + ")");
        return false;
    }
    return true;
}
}  // namespace

HResult Device::create_resource(const GuestResourceDesc& desc, const GuestHeapProperties& heap, uint32_t heap_flags,
                                uint32_t initial_state, com::Ref<Heap> placed_heap, uint64_t heap_offset,
                                uint64_t address, bool reserved, const Guid& riid, OutPtr out) {
    if (!validate_desc(*this, desc)) {
        return kEInvalidArg;
    }
    if (placed_heap && heap_offset + (desc.Dimension == ResourceDimension::Buffer ? desc.Width : 0) >
                           placed_heap->desc().SizeInBytes) {
        note_bad_argument("placed resource exceeds its heap");
        return kEInvalidArg;
    }
    Resource::Placement pl;
    pl.heap = heap;
    pl.heap_flags = heap_flags;
    pl.placed_heap = std::move(placed_heap);
    pl.heap_offset = heap_offset;
    pl.address = address;
    pl.reserved = reserved;
    auto resource =
        com::create_object<Resource>(com::implements(kID3D12Resource), device_ref(this), desc, std::move(pl), initial_state);
    if (resource && !resource->initialize()) {
        return kEOutOfMemory;
    }
    return hand_out(std::move(resource), riid, out);
}

com::Ref<Resource> Device::create_internal_buffer(uint64_t size) {
    GuestResourceDesc desc{};
    desc.Dimension = ResourceDimension::Buffer;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleCount = 1;
    desc.Layout = 1;  // ROW_MAJOR
    Resource::Placement pl;
    pl.heap.Type = HeapType::Default;
    auto resource = com::create_object<Resource>(com::implements(kID3D12Resource), device_ref(this), desc, std::move(pl),
                                                 uint32_t{0});
    if (!resource || !resource->initialize()) {
        return {};
    }
    return resource;
}

HResult Device::CreateCommittedResource(com::CallContext& ctx) {
    // (pHeapProperties, HeapFlags, pDesc, InitialResourceState, pOptimizedClearValue, riid, ppvResource)
    GuestHeapProperties props{};
    GuestResourceDesc desc{};
    Guid riid{};
    if (!com::read_guest(ctx.int_arg(1), props) || !com::read_guest(ctx.int_arg(3), desc) ||
        !com::read_guest(ctx.int_arg(6), riid)) {
        note_bad_argument("CreateCommittedResource: unreadable arguments");
        return kEInvalidArg;
    }
    return create_resource(desc, props, static_cast<uint32_t>(ctx.int_arg(2)), static_cast<uint32_t>(ctx.int_arg(4)),
                           {}, 0, 0, false, riid, OutPtr(ctx.int_arg(7)));
}

HResult Device::CreateCommittedResource3(com::CallContext& ctx) {
    // (pHeapProperties, HeapFlags, pDesc (DESC1), InitialLayout, pOptimizedClearValue,
    //  pProtectedSession, NumCastableFormats, pCastableFormats, riid, ppvResource)
    GuestHeapProperties props{};
    GuestResourceDesc desc{};
    Guid riid{};
    if (!com::read_guest(ctx.int_arg(1), props) || !com::read_guest(ctx.int_arg(3), &desc, 52) ||
        !com::read_guest(ctx.int_arg(9), riid)) {
        note_bad_argument("CreateCommittedResource (Xbox slot 127): unreadable arguments");
        return kEInvalidArg;
    }
    // Enhanced-barrier layouts start every resource in COMMON for the state tracker.
    return create_resource(desc, props, static_cast<uint32_t>(ctx.int_arg(2)), d3d::ResourceStates::Common, {}, 0, 0,
                           false, riid, OutPtr(ctx.int_arg(10)));
}

HResult Device::CreateHeap(const GuestHeapDesc* desc, const Guid& riid, OutPtr out) {
    if (desc == nullptr || desc->SizeInBytes == 0 || desc->Properties.Type < 1 || desc->Properties.Type > 4) {
        note_bad_argument("CreateHeap: invalid descriptor");
        return kEInvalidArg;
    }
    auto heap = com::create_object<Heap>(com::implements(kID3D12Heap), device_ref(this), *desc);
    if (heap && !heap->valid()) {
        note_bad_argument("CreateHeap: out of guest memory for " + std::to_string(desc->SizeInBytes) + " bytes");
        return kEOutOfMemory;
    }
    return hand_out(std::move(heap), riid, out);
}

HResult Device::CreatePlacedResource(com::CallContext& ctx) {
    // (pHeap, HeapOffset, pDesc, InitialState, pOptimizedClearValue, riid, ppvResource)
    auto heap_arg = InterfaceArg<IHeapHost>::resolve(ctx.int_arg(1));
    GuestResourceDesc desc{};
    Guid riid{};
    if (!heap_arg || !com::read_guest(ctx.int_arg(3), desc) || !com::read_guest(ctx.int_arg(6), riid)) {
        note_bad_argument("CreatePlacedResource: invalid heap or unreadable arguments");
        return kEInvalidArg;
    }
    auto heap = com::Ref<Heap>::share(static_cast<Heap*>(heap_arg.get()));
    return create_resource(desc, GuestHeapProperties{}, 0, static_cast<uint32_t>(ctx.int_arg(4)), std::move(heap),
                           ctx.int_arg(2), 0, false, riid, OutPtr(ctx.int_arg(7)));
}

HResult Device::CreatePlacedResourceX(com::CallContext& ctx) {
    // Xbox slot 133: (address, pDesc, InitialState, pOptimizedClearValue, riid, ppvResource)
    const uint64_t address = ctx.int_arg(1);
    GuestResourceDesc desc{};
    Guid riid{};
    if (address == 0 || !com::read_guest(ctx.int_arg(2), &desc, 52) || !com::read_guest(ctx.int_arg(5), riid)) {
        note_bad_argument("CreatePlacedResource (Xbox slot 133): unreadable arguments");
        return kEInvalidArg;
    }
    GuestHeapProperties props{};
    props.Type = HeapType::Custom;
    props.CPUPageProperty = 2;
    return create_resource(desc, props, 0, static_cast<uint32_t>(ctx.int_arg(3)), {}, 0, address, false, riid,
                           OutPtr(ctx.int_arg(6)));
}

HResult Device::CreateReservedResource(uint64_t desc_va, uint32_t state, uint64_t, const Guid& riid, OutPtr out) {
    GuestResourceDesc desc{};
    if (!com::read_guest(desc_va, desc)) {
        note_bad_argument("CreateReservedResource: unreadable descriptor");
        return kEInvalidArg;
    }
    return create_resource(desc, GuestHeapProperties{}, 0, state, {}, 0, 0, true, riid, out);
}

// ---------------------------------------------------------------------------------------------
// Device: views
// ---------------------------------------------------------------------------------------------

namespace {
uint32_t resource_id(const InterfaceArg<IResourceHost>& r) {
    return r ? static_cast<Resource*>(r.get())->id() : 0u;
}
}  // namespace

bool parse_srv_desc(const GuestShaderResourceViewDesc& g, d3d::ViewDesc* out) {
    d3d::ViewDesc vd;
    vd.format = g.Format;
    vd.dimension = g.ViewDimension;
    vd.component_mapping = g.Shader4ComponentMapping;
    const uint32_t* u = g.u;
    switch (g.ViewDimension) {
    case d3d::ViewDimension::Buffer:
        vd.first_element = u64_at(u, 0);
        vd.num_elements = u[2];
        vd.structure_byte_stride = u[3];
        vd.flags = u[4];
        break;
    case d3d::ViewDimension::Texture1D:
    case d3d::ViewDimension::Texture3D:
    case d3d::ViewDimension::TextureCube:
        vd.first_mip = u[0];
        vd.mip_levels = mips_or_all(u[1]);
        vd.min_lod_clamp = f32(u[2]);
        break;
    case d3d::ViewDimension::Texture1DArray:
    case d3d::ViewDimension::TextureCubeArray:
        vd.first_mip = u[0];
        vd.mip_levels = mips_or_all(u[1]);
        vd.first_array_slice = u[2];
        vd.array_size = u[3];
        vd.min_lod_clamp = f32(u[4]);
        break;
    case d3d::ViewDimension::Texture2D:
        vd.first_mip = u[0];
        vd.mip_levels = mips_or_all(u[1]);
        vd.plane_slice = u[2];
        vd.min_lod_clamp = f32(u[3]);
        break;
    case d3d::ViewDimension::Texture2DArray:
        vd.first_mip = u[0];
        vd.mip_levels = mips_or_all(u[1]);
        vd.first_array_slice = u[2];
        vd.array_size = u[3];
        vd.plane_slice = u[4];
        vd.min_lod_clamp = f32(u[5]);
        break;
    case d3d::ViewDimension::Texture2DMs:
        break;
    case d3d::ViewDimension::Texture2DMsArray:
        vd.first_array_slice = u[0];
        vd.array_size = u[1];
        break;
    case 11:  // RAYTRACING_ACCELERATION_STRUCTURE: Location
        vd.first_element = u64_at(u, 0);
        break;
    default:
        return false;
    }
    *out = vd;
    return true;
}

bool parse_uav_desc(const GuestUnorderedAccessViewDesc& g, d3d::ViewDesc* out) {
    d3d::ViewDesc vd;
    vd.format = g.Format;
    vd.dimension = g.ViewDimension;
    const uint32_t* u = g.u;
    switch (g.ViewDimension) {
    case d3d::ViewDimension::Buffer:
        vd.first_element = u64_at(u, 0);
        vd.num_elements = u[2];
        vd.structure_byte_stride = u[3];
        vd.counter_offset_in_bytes = u64_at(u, 4);
        vd.flags = u[6];
        break;
    case d3d::ViewDimension::Texture1D:
        vd.first_mip = u[0];
        break;
    case d3d::ViewDimension::Texture1DArray:
    case d3d::ViewDimension::Texture3D:
        vd.first_mip = u[0];
        vd.first_array_slice = u[1];
        vd.array_size = u[2];
        break;
    case d3d::ViewDimension::Texture2D:
        vd.first_mip = u[0];
        vd.plane_slice = u[1];
        break;
    case d3d::ViewDimension::Texture2DArray:
        vd.first_mip = u[0];
        vd.first_array_slice = u[1];
        vd.array_size = u[2];
        vd.plane_slice = u[3];
        break;
    case d3d::ViewDimension::Texture2DMs:
        break;
    case d3d::ViewDimension::Texture2DMsArray:
        vd.first_array_slice = u[0];
        vd.array_size = u[1];
        break;
    default:
        return false;
    }
    *out = vd;
    return true;
}

void Device::CreateShaderResourceView(InterfaceArg<IResourceHost> resource, uint64_t desc_va, uint64_t dest) {
    d3d::ViewDesc vd;
    const d3d::ViewDesc* desc = nullptr;
    if (desc_va != 0) {
        GuestShaderResourceViewDesc g{};
        if (!com::read_guest(desc_va, g)) {
            note_bad_argument("CreateShaderResourceView: unreadable descriptor");
            return;
        }
        if (!parse_srv_desc(g, &vd)) {
            note_bad_argument("CreateShaderResourceView: invalid view dimension " + std::to_string(g.ViewDimension));
            return;
        }
        desc = &vd;
    }
    if (va_watch::active()) {
        va_watch_resource("descriptor SRV", static_cast<const Resource*>(resource.get()), "CreateShaderResourceView at handle " + hex(dest), dest);
    }
    const d3d::Status s = heaps_.create_shader_resource_view(resource_id(resource), desc, d3d::CpuDescriptorHandle{dest});
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CreateShaderResourceView: ") + d3d::status_name(s));
        return;
    }
    store_descriptor_words(dest);
}

void Device::CreateUnorderedAccessView(InterfaceArg<IResourceHost> resource, InterfaceArg<IResourceHost> counter,
                                       uint64_t desc_va, uint64_t dest) {
    d3d::ViewDesc vd;
    const d3d::ViewDesc* desc = nullptr;
    if (desc_va != 0) {
        GuestUnorderedAccessViewDesc g{};
        if (!com::read_guest(desc_va, g)) {
            note_bad_argument("CreateUnorderedAccessView: unreadable descriptor");
            return;
        }
        if (!parse_uav_desc(g, &vd)) {
            note_bad_argument("CreateUnorderedAccessView: invalid view dimension " + std::to_string(g.ViewDimension));
            return;
        }
        desc = &vd;
    }
    if (va_watch::active()) {
        va_watch_resource("descriptor UAV", static_cast<const Resource*>(resource.get()), "CreateUnorderedAccessView at handle " + hex(dest), dest);
    }
    const d3d::Status s = heaps_.create_unordered_access_view(resource_id(resource), resource_id(counter), desc,
                                                              d3d::CpuDescriptorHandle{dest});
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CreateUnorderedAccessView: ") + d3d::status_name(s));
        return;
    }
    store_descriptor_words(dest);
}

void Device::CreateRenderTargetView(InterfaceArg<IResourceHost> resource, uint64_t desc_va, uint64_t dest) {
    d3d::ViewDesc vd;
    const d3d::ViewDesc* desc = nullptr;
    if (desc_va != 0) {
        GuestRenderTargetViewDesc g{};
        if (!com::read_guest(desc_va, g)) {
            note_bad_argument("CreateRenderTargetView: unreadable descriptor");
            return;
        }
        vd.format = g.Format;
        vd.dimension = g.ViewDimension;
        const uint32_t* u = g.u;
        switch (g.ViewDimension) {
        case d3d::ViewDimension::Buffer:
            vd.first_element = u64_at(u, 0);
            vd.num_elements = u[2];
            break;
        case d3d::ViewDimension::Texture1D:
            vd.first_mip = u[0];
            break;
        case d3d::ViewDimension::Texture1DArray:
        case d3d::ViewDimension::Texture3D:
            vd.first_mip = u[0];
            vd.first_array_slice = u[1];
            vd.array_size = u[2];
            break;
        case d3d::ViewDimension::Texture2D:
            vd.first_mip = u[0];
            vd.plane_slice = u[1];
            break;
        case d3d::ViewDimension::Texture2DArray:
            vd.first_mip = u[0];
            vd.first_array_slice = u[1];
            vd.array_size = u[2];
            vd.plane_slice = u[3];
            break;
        case d3d::ViewDimension::Texture2DMs:
            break;
        case d3d::ViewDimension::Texture2DMsArray:
            vd.first_array_slice = u[0];
            vd.array_size = u[1];
            break;
        default:
            note_bad_argument("CreateRenderTargetView: invalid view dimension " + std::to_string(g.ViewDimension));
            return;
        }
        desc = &vd;
    }
    if (va_watch::active()) {
        va_watch_resource("descriptor RTV", static_cast<const Resource*>(resource.get()), "CreateRenderTargetView at handle " + hex(dest));
    }
    const uint32_t res_id = resource_id(resource);
    const d3d::Status s = heaps_.create_render_target_view(res_id, desc, d3d::CpuDescriptorHandle{dest});
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CreateRenderTargetView: ") + d3d::status_name(s));
    } else if (res_id != 0) {
        texture_budget().set_texture_pinned(res_id, true);
    }
}

void Device::CreateDepthStencilView(InterfaceArg<IResourceHost> resource, uint64_t desc_va, uint64_t dest) {
    d3d::ViewDesc vd;
    const d3d::ViewDesc* desc = nullptr;
    if (desc_va != 0) {
        GuestDepthStencilViewDesc g{};
        if (!com::read_guest(desc_va, g)) {
            note_bad_argument("CreateDepthStencilView: unreadable descriptor");
            return;
        }
        vd.format = g.Format;
        vd.dimension = g.ViewDimension;
        vd.flags = g.Flags;
        const uint32_t* u = g.u;
        switch (g.ViewDimension) {
        case d3d::DsvDimension::Texture1D:
        case d3d::DsvDimension::Texture2D:
            vd.first_mip = u[0];
            break;
        case d3d::DsvDimension::Texture1DArray:
        case d3d::DsvDimension::Texture2DArray:
            vd.first_mip = u[0];
            vd.first_array_slice = u[1];
            vd.array_size = u[2];
            break;
        case d3d::DsvDimension::Texture2DMs:
            break;
        case d3d::DsvDimension::Texture2DMsArray:
            vd.first_array_slice = u[0];
            vd.array_size = u[1];
            break;
        default:
            note_bad_argument("CreateDepthStencilView: invalid view dimension " + std::to_string(g.ViewDimension));
            return;
        }
        desc = &vd;
    }
    const uint32_t res_id = resource_id(resource);
    const d3d::Status s = heaps_.create_depth_stencil_view(res_id, desc, d3d::CpuDescriptorHandle{dest});
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CreateDepthStencilView: ") + d3d::status_name(s));
    } else if (res_id != 0) {
        texture_budget().set_texture_pinned(res_id, true);
    }
}

// ---------------------------------------------------------------------------------------------
// Pipeline states
// ---------------------------------------------------------------------------------------------

PipelineState::PipelineState(com::Ref<Device> device, com::Ref<RootSignature> root_signature)
    : ChildBase(std::move(device)), root_signature_(std::move(root_signature)) {
    device_->pipeline_states.fetch_add(1);
}

PipelineState::~PipelineState() {
    if (graphics_ || mesh_) {
        CommandEncoder enc;
        if (graphics_) {
            device_->state_bridge().release_pipeline_state(std::move(graphics_), enc);
        }
        if (mesh_) {
            device_->state_bridge().release_mesh_pipeline_state(std::move(mesh_), enc);
        }
        if (enc.size() != 0) {
            device_->submit(enc);
        }
    }
    device_->pipeline_states.fetch_sub(1);
}

HResult PipelineState::GetCachedBlob(OutPtr blob) {
    if (blob.is_null()) {
        return kEPointer;
    }
    auto b = Blob::create(nullptr, 0);
    blob.write(b ? b.detach(kID3DBlob) : 0);
    return b ? kSOk : kEOutOfMemory;
}

namespace {

com::Ref<RootSignature> root_signature_ref(uint64_t va) {
    if (va == 0) {
        return {};
    }
    auto arg = InterfaceArg<IRootSignatureHost>::resolve(va);
    return arg ? com::Ref<RootSignature>::share(static_cast<RootSignature*>(arg.get())) : com::Ref<RootSignature>{};
}

}  // namespace

GraphicsPsoSource& GraphicsPsoSource::operator=(const GraphicsPsoSource& other) {
    if (this != &other) {
        desc = other.desc;
        semantic_names = other.semantic_names;
        input = other.input;
        root_signature = other.root_signature;
        rect_list = other.rect_list;
        native_vs = other.native_vs;
        pack_vs_key = other.pack_vs_key;
        pack_ps_key = other.pack_ps_key;
        vs_fetches = other.vs_fetches;
        reflected = other.reflected;
        vs_digest = other.vs_digest;
        ps_digest = other.ps_digest;
        native_ps = other.native_ps;
        fix_pointers();
    }
    return *this;
}

void GraphicsPsoSource::fix_pointers() {
    for (size_t i = 0; i < input.size() && i < semantic_names.size(); ++i) {
        input[i].SemanticName = semantic_names[i].c_str();
    }
    desc.pInputElementDescs = input.empty() ? nullptr : input.data();
    desc.NumInputElements = static_cast<uint32_t>(input.size());
    desc.vs_input_fetches = reflected ? vs_fetches.data() : nullptr;
    desc.vs_input_fetch_count = reflected ? static_cast<uint32_t>(vs_fetches.size()) : 0u;
}

void convert_blend_desc(const GuestBlendDesc& g, pso::D3D12BlendDesc* out) {
    out->AlphaToCoverageEnable = g.AlphaToCoverageEnable != 0;
    out->IndependentBlendEnable = g.IndependentBlendEnable != 0;
    for (int i = 0; i < 8; ++i) {
        const GuestRenderTargetBlendDesc& s = g.RenderTarget[i];
        pso::D3D12RenderTargetBlendDesc& t = out->RenderTarget[i];
        t.BlendEnable = s.BlendEnable != 0;
        t.LogicOpEnable = s.LogicOpEnable != 0;
        t.SrcBlend = static_cast<pso::D3D12Blend>(s.SrcBlend);
        t.DestBlend = static_cast<pso::D3D12Blend>(s.DestBlend);
        t.BlendOp = static_cast<pso::D3D12BlendOp>(s.BlendOp);
        t.SrcBlendAlpha = static_cast<pso::D3D12Blend>(s.SrcBlendAlpha);
        t.DestBlendAlpha = static_cast<pso::D3D12Blend>(s.DestBlendAlpha);
        t.BlendOpAlpha = static_cast<pso::D3D12BlendOp>(s.BlendOpAlpha);
        t.LogicOp = static_cast<pso::D3D12LogicOp>(s.LogicOp);
        t.RenderTargetWriteMask = s.RenderTargetWriteMask;
    }
}

void convert_rasterizer_desc(const GuestRasterizerDesc& r, pso::D3D12RasterizerDesc* out) {
    out->FillMode = static_cast<pso::D3D12FillMode>(r.FillMode);
    out->CullMode = static_cast<pso::D3D12CullMode>(r.CullMode);
    out->FrontCounterClockwise = r.FrontCounterClockwise != 0;
    out->DepthBias = r.DepthBias;
    out->DepthBiasClamp = r.DepthBiasClamp;
    out->SlopeScaledDepthBias = r.SlopeScaledDepthBias;
    out->DepthClipEnable = r.DepthClipEnable != 0;
    out->MultisampleEnable = r.MultisampleEnable != 0;
    out->AntialiasedLineEnable = r.AntialiasedLineEnable != 0;
    out->ForcedSampleCount = r.ForcedSampleCount;
    out->ConservativeRaster = static_cast<pso::D3D12ConservativeRasterizationMode>(r.ConservativeRaster);
}

void convert_depth_stencil_desc(const GuestDepthStencilDesc& ds, pso::D3D12DepthStencilDesc* out) {
    out->DepthEnable = ds.DepthEnable != 0;
    out->DepthWriteMask = static_cast<pso::D3D12DepthWriteMask>(ds.DepthWriteMask);
    out->DepthFunc = static_cast<pso::D3D12ComparisonFunc>(ds.DepthFunc);
    out->StencilEnable = ds.StencilEnable != 0;
    out->StencilReadMask = ds.StencilReadMask;
    out->StencilWriteMask = ds.StencilWriteMask;
    auto op = [](const GuestDepthStencilOpDesc& s) {
        pso::D3D12DepthStencilOpDesc o;
        o.StencilFailOp = static_cast<pso::D3D12StencilOp>(s.StencilFailOp);
        o.StencilDepthFailOp = static_cast<pso::D3D12StencilOp>(s.StencilDepthFailOp);
        o.StencilPassOp = static_cast<pso::D3D12StencilOp>(s.StencilPassOp);
        o.StencilFunc = static_cast<pso::D3D12ComparisonFunc>(s.StencilFunc);
        return o;
    };
    out->FrontFace = op(ds.FrontFace);
    out->BackFace = op(ds.BackFace);
}

void PipelineState::initialize_guest_payload() {
    const uint64_t payload[2] = {xbox::kPipelineStateTag, identity()};
    com::write_guest(payload_address(), payload, sizeof(payload));
}

HResult Device::CreateGraphicsPipelineState(uint64_t desc_va, const Guid& riid, OutPtr out) {
    os::win32::HostStallScope stall;  // pipeline/shader builds can block the guest thread
    GuestGraphicsPipelineStateDesc g{};
    if (desc_va == 0 || !com::read_guest(desc_va, g)) {
        note_bad_argument("CreateGraphicsPipelineState: unreadable descriptor");
        return kEInvalidArg;
    }
    return create_graphics_pso(g, riid, out);
}

HResult Device::create_graphics_pso(const GuestGraphicsPipelineStateDesc& g, const Guid& riid, OutPtr out) {
    GraphicsPsoSource src;
    src.root_signature = root_signature_ref(g.pRootSignature);
    if (g.pRootSignature != 0 && !src.root_signature) {
        note_bad_argument("CreateGraphicsPipelineState: invalid root signature " + hex(g.pRootSignature));
        return kEInvalidArg;
    }
    pso::D3D12GraphicsPsoDesc& d = src.desc;
    NativeStageRecord embedded_vs, embedded_ps;
    if (!read_guest_shader(*this, g.VS, "VS", &d.vs, &src.vs_digest, &embedded_vs, xbox::EmbeddedStage::Vs) ||
        !read_guest_shader(*this, g.PS, "PS", &d.ps, &src.ps_digest, &embedded_ps, xbox::EmbeddedStage::Ps) ||
        !read_guest_shader(*this, g.DS, "DS", &d.ds) || !read_guest_shader(*this, g.HS, "HS", &d.hs) ||
        !read_guest_shader(*this, g.GS, "GS", &d.gs)) {
        return kEInvalidArg;
    }
    if (d.vs == 0) {
        note_bad_argument("CreateGraphicsPipelineState: no vertex shader");
        return kEInvalidArg;
    }
    dxbc_isg::global_cache().cache_from_guest(d.vs, g.VS.pShaderBytecode, g.VS.BytecodeLength);
    // Xbox rectangle topology type: kept as triangles plus a flag (d3d12_xs_xbox.h).
    src.rect_list = g.PrimitiveTopologyType == xbox::kTopologyTypeRect;
    const uint32_t topology_type = src.rect_list ? 3u : g.PrimitiveTopologyType;
    if (g.NumRenderTargets > 8 || g.InputLayout.NumElements > kMaxInputElements || topology_type > 4) {
        note_bad_argument("CreateGraphicsPipelineState: out-of-range counts or topology type (render targets " +
                          std::to_string(g.NumRenderTargets) + ", input elements " +
                          std::to_string(g.InputLayout.NumElements) + ", topology type " +
                          std::to_string(g.PrimitiveTopologyType) + ")");
        return kEInvalidArg;
    }
    if (src.rect_list) {
        count(xbox::Counter::RectListPipelineStates);
    }
    // Join each DXIL stage to the console-native stage compiled from the same shader (only stages
    // indexed by slot 57 with refuse_native_pipelines; d3d12_xs_xbox.h).
    if (native_index_size() != 0) {
        static const DxilDigest kZero{};
        for (auto [digest, record] : {std::pair{&src.vs_digest, &src.native_vs}, std::pair{&src.ps_digest, &src.native_ps}}) {
            if (*digest == kZero) {
                continue;
            }
            count(find_native_stage(*digest, record) ? xbox::Counter::DxilStagesJoined
                                                     : xbox::Counter::DxilStagesNotJoined);
        }
    }
    // A stage no slot-57 stage joins runs the native code its own container carries (G66).
    for (auto [embedded, record] : {std::pair{&embedded_vs, &src.native_vs}, std::pair{&embedded_ps, &src.native_ps}}) {
        if (record->identity == 0 && embedded->identity != 0) {
            *record = *embedded;
            count(xbox::Counter::DxilStagesEmbeddedNative);
        }
    }
    d.stream_output_enabled = g.StreamOutput.NumEntries > 0;
    convert_blend_desc(g.BlendState, &d.BlendState);
    d.SampleMask = g.SampleMask;
    convert_rasterizer_desc(g.RasterizerState, &d.RasterizerState);
    convert_depth_stencil_desc(g.DepthStencilState, &d.DepthStencilState);
    // Input layout: semantic names are guest strings, copied into the source.
    std::vector<GuestInputElementDesc> elements(g.InputLayout.NumElements);
    src.semantic_names.assign(g.InputLayout.NumElements, std::string());
    src.input.assign(g.InputLayout.NumElements, pso::D3D12InputElementDesc{});
    for (uint32_t i = 0; i < g.InputLayout.NumElements; ++i) {
        if (!com::read_guest(g.InputLayout.pInputElementDescs + sizeof(GuestInputElementDesc) * i, elements[i])) {
            note_bad_argument("CreateGraphicsPipelineState: unreadable input element " + std::to_string(i));
            return kEInvalidArg;
        }
        for (uint32_t c = 0; c < 64; ++c) {
            char ch = 0;
            if (!com::read_guest(elements[i].SemanticName + c, &ch, 1)) {
                note_bad_argument("CreateGraphicsPipelineState: unreadable semantic name of element " + std::to_string(i));
                return kEInvalidArg;
            }
            if (ch == 0) {
                break;
            }
            src.semantic_names[i].push_back(ch);
        }
    }
    for (uint32_t i = 0; i < g.InputLayout.NumElements; ++i) {
        const GuestInputElementDesc& e = elements[i];
        pso::D3D12InputElementDesc& t = src.input[i];
        t.SemanticIndex = e.SemanticIndex;
        t.Format = static_cast<pso::DxgiFormat>(e.Format);
        t.InputSlot = e.InputSlot;
        t.AlignedByteOffset = e.AlignedByteOffset;
        t.InputSlotClass = static_cast<pso::D3D12InputClassification>(e.InputSlotClass);
        t.InstanceDataStepRate = e.InstanceDataStepRate;
    }
    d.IBStripCutValue = static_cast<pso::D3D12IndexBufferStripCutValue>(g.IBStripCutValue);
    d.PrimitiveTopologyType = static_cast<pso::D3D12PrimitiveTopologyType>(topology_type);
    d.NumRenderTargets = g.NumRenderTargets;
    for (int i = 0; i < 8; ++i) {
        d.RTVFormats[i] = static_cast<pso::DxgiFormat>(g.RTVFormats[i]);
    }
    d.DSVFormat = static_cast<pso::DxgiFormat>(g.DSVFormat);
    d.SampleDesc.Count = g.SampleCount;
    d.SampleDesc.Quality = g.SampleQuality;
    return create_graphics_pso_from(std::move(src), riid, out);
}

// Pipeline layout from a root signature (convention in Device::resolve_with_pack).
bridge::PipelineLayoutDesc layout_from_root_signature(const d3d::RootSignatureDesc& rs) {
    // WebGPU core per-stage binding limits per resource class: keep every resource class
    // represented and every emitted BindGroupLayout valid even when a root signature declares
    // oversized descriptor tables (e.g. 240 SRVs / 19 UAVs / 17 CBVs / 24 static samplers).
    constexpr uint32_t kMaxCbvBindingsPerStage = 12u;
    constexpr uint32_t kMaxSrvBindingsPerStage = 16u;
    constexpr uint32_t kMaxUavBindingsPerStage = 8u;
    constexpr uint32_t kMaxSamplerBindingsPerStage = 16u;

    bridge::GroupLayoutDesc group;
    uint32_t binding = 0;
    uint32_t cbv_count = 0;
    uint32_t srv_count = 0;
    uint32_t uav_count = 0;
    uint32_t sampler_count = 0;
    auto add = [&](GpuBindingLayoutType type, uint8_t binding_type, uint8_t view_dimension, d3d::DescriptorRangeType cls,
                   uint32_t reg, uint32_t space, bool root_constants) {
        bridge::LayoutBinding b;
        b.entry.binding = binding;
        b.entry.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
        b.entry.type = static_cast<uint8_t>(type);
        b.entry.binding_type = binding_type;
        b.entry.view_dimension = view_dimension;
        b.join.binding = binding;
        b.join.register_class = cls;
        b.join.shader_register = reg;
        b.join.register_space = space;
        b.join.root_constants = root_constants;
        group.bindings.push_back(b);
        ++binding;
    };
    auto add_class = [&](d3d::DescriptorRangeType cls, uint32_t reg, uint32_t space, bool root_constants) {
        switch (cls) {
            case d3d::DescriptorRangeType::Cbv:
                if (cbv_count >= kMaxCbvBindingsPerStage) {
                    return;
                }
                ++cbv_count;
                add(GpuBindingLayoutType::Buffer, static_cast<uint8_t>(GpuBufferBindingType::Uniform), 0, cls, reg, space,
                    root_constants);
                break;
            case d3d::DescriptorRangeType::Srv:
                if (srv_count >= kMaxSrvBindingsPerStage) {
                    return;
                }
                ++srv_count;
                add(GpuBindingLayoutType::Texture, static_cast<uint8_t>(GpuTextureSampleType::Float),
                    static_cast<uint8_t>(GpuTextureViewDimension::Dim2D), cls, reg, space, false);
                break;
            case d3d::DescriptorRangeType::Uav:
                if (uav_count >= kMaxUavBindingsPerStage) {
                    return;
                }
                ++uav_count;
                add(GpuBindingLayoutType::Buffer, static_cast<uint8_t>(GpuBufferBindingType::Storage), 0, cls, reg, space,
                    false);
                break;
            case d3d::DescriptorRangeType::Sampler:
                if (sampler_count >= kMaxSamplerBindingsPerStage) {
                    return;
                }
                ++sampler_count;
                add(GpuBindingLayoutType::Sampler, static_cast<uint8_t>(GpuSamplerBindingType::Filtering), 0, cls, reg,
                    space, false);
                break;
        }
    };
    for (const d3d::RootParameterDesc& p : rs.parameters) {
        switch (p.parameter_type) {
            case d3d::RootParameterType::DescriptorTable:
                for (const d3d::DescriptorRangeDesc& r : p.ranges) {
                    const uint32_t n = r.num_descriptors == d3d::kUnboundedDescriptorCount ? 1 : r.num_descriptors;
                    for (uint32_t i = 0; i < n; ++i) {
                        add_class(r.range_type, r.base_shader_register + i, r.register_space, false);
                    }
                }
                break;
            case d3d::RootParameterType::Constants32Bit:
                add_class(d3d::DescriptorRangeType::Cbv, p.shader_register, p.register_space, true);
                break;
            case d3d::RootParameterType::Cbv:
                add_class(d3d::DescriptorRangeType::Cbv, p.shader_register, p.register_space, false);
                break;
            case d3d::RootParameterType::Srv:
                add_class(d3d::DescriptorRangeType::Srv, p.shader_register, p.register_space, false);
                break;
            case d3d::RootParameterType::Uav:
                add_class(d3d::DescriptorRangeType::Uav, p.shader_register, p.register_space, false);
                break;
        }
    }
    for (const d3d::StaticSamplerDesc& s : rs.static_samplers) {
        add_class(d3d::DescriptorRangeType::Sampler, s.shader_register, s.register_space, false);
    }
    bridge::PipelineLayoutDesc layout;
    layout.groups.push_back(std::move(group));
    return layout;
}

size_t Device::reflection_join_failures() const {
    std::lock_guard<std::mutex> lock(pack_mutex_);
    return reflection_failures_.size();
}

uint32_t Device::module_locked(uint64_t key, GpuShaderStage stage, const std::string& code) {
    if (options_.shader_pack && !pack_table_) {
        pack_table_ = std::make_unique<PackModuleTable>(*options_.shader_pack);
    }
    if (pack_table_) {
        const uint32_t id = pack_table_->get_or_create(key, [&](uint32_t new_id) {
            CommandEncoder enc;
            enc.create_shader_module(new_id, stage, code);
            submit(enc);
        });
        if (id != 0) {
            return id;
        }
    }
    auto it = pack_modules_.find(key);
    if (it != pack_modules_.end()) {
        return it->second;
    }
    const uint32_t id = allocate_id();
    CommandEncoder enc;
    enc.create_shader_module(id, stage, code);
    submit(enc);
    pack_modules_.emplace(key, id);
    return id;
}

uint32_t Device::pack_binding_shift(uint64_t key) const {
    const StageReflectionIndex* refl = stage_reflection();
    if (refl == nullptr) {
        return 0;
    }
    const auto it = refl->find(key);
    return it != refl->end() ? it->second.group0_binding_shift : 0;
}

uint32_t Device::pack_module_locked(uint64_t key, GpuShaderStage stage) {
    return module_locked(key, stage, pack_key_code(key, pack_binding_shift(key)));
}

bool Device::prewarm_pack_modules(uint32_t kind, uint64_t key0, uint64_t key1) {
    if (!options_.shader_pack || key0 == 0) {
        return false;
    }
    const ShaderPackIndex& pack = *options_.shader_pack;
    if (pack.find(key0) == pack.end() || (key1 != 0 && pack.find(key1) == pack.end())) {
        return false;
    }
    std::lock_guard<std::mutex> lock(pack_mutex_);
    if (kind == kPrewarmKindCompute) {
        pack_module_locked(key0, GpuShaderStage::Compute);
        return true;
    }
    pack_module_locked(key0, GpuShaderStage::Vertex);
    if (key1 != 0) {
        pack_module_locked(key1, GpuShaderStage::Fragment);
    }
    return true;
}

bridge::PrewarmPipelineResult Device::prewarm_pipeline(uint32_t task_id, uint32_t kind, uint64_t key0, uint64_t key1,
                                                       const std::vector<uint8_t>& detail) {
    using Result = bridge::PrewarmPipelineResult;
    PrewarmPipelineDesc desc;
    if (!options_.shader_pack || !decode_prewarm_pipeline_desc(detail.data(), detail.size(), &desc) ||
        desc.kind != kind || desc.pack_key0 != key0 || desc.pack_key1 != key1) {
        pipeline_prewarm().note_fail_cause(PrewarmFailCause::Desc);
        return Result::Failed;
    }
    if (kind != kPrewarmKindCompute && desc.has_layout) {
        const uint64_t fs_key = desc.has_mesh_vs ? key0 : key1;
        if (fs_key != 0 && pack_binding_shift(fs_key) != 0) {
            // A warm list recorded before the fragment stage was renumbered holds a layout for the old
            // numbers: leave that pipeline to the title's own (reflected) request.
            const StageReflection& ps = stage_reflection()->at(fs_key);
            for (const ReflectedBinding& b : ps.bindings) {
                if (b.group != 0) {
                    continue;
                }
                const bool listed =
                    !desc.layout.groups.empty() &&
                    std::any_of(desc.layout.groups[0].bindings.begin(), desc.layout.groups[0].bindings.end(),
                                [&](const bridge::LayoutBinding& lb) { return lb.entry.binding == b.binding; });
                if (!listed) {
                    pipeline_prewarm().note_fail_cause(PrewarmFailCause::LegacyLayout);
                    return Result::Failed;
                }
            }
        }
    }
    uint32_t vs_module = 0;
    uint32_t fs_module = 0;
    if (desc.has_mesh_vs) {
        if (key0 == 0 || options_.shader_pack->find(key0) == options_.shader_pack->end()) {
            pipeline_prewarm().note_fail_cause(PrewarmFailCause::Pack);
            return Result::Failed;
        }
        const bridge::MeshInterstageRemap* remap_ptr = desc.mesh_vs_has_remap ? &desc.mesh_vs_remap : nullptr;
        const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(desc.mesh_vs_output, remap_ptr);
        std::lock_guard<std::mutex> lock(pack_mutex_);
        vs_module = module_locked(draw_vs, GpuShaderStage::Vertex,
                                  bridge::mesh_draw_vertex_wgsl(desc.mesh_vs_output, remap_ptr));
        fs_module = pack_module_locked(key0, GpuShaderStage::Fragment);
    } else {
        if (!prewarm_pack_modules(kind, key0, key1)) {
            pipeline_prewarm().note_fail_cause(PrewarmFailCause::Pack);
            return Result::Failed;
        }
        std::lock_guard<std::mutex> lock(pack_mutex_);
        if (pack_table_) {
            vs_module = pack_table_->id_of(key0);
            fs_module = key1 != 0 ? pack_table_->id_of(key1) : 0;
        }
    }
    const Result result =
        bridge_->prewarm_pipeline(desc, vs_module, fs_module, task_id, [this](CommandEncoder& enc) { submit(enc); });
    switch (result) {
        case Result::FailedModule: pipeline_prewarm().note_fail_cause(PrewarmFailCause::Module); break;
        case Result::FailedLayout: pipeline_prewarm().note_fail_cause(PrewarmFailCause::Layout); break;
        case Result::FailedCreate: pipeline_prewarm().note_fail_cause(PrewarmFailCause::Create); break;
        default: break;
    }
    return result;
}

bool Device::resolve_with_pack(GraphicsPsoSource& src, uint64_t* vs_key, uint64_t* ps_key) {
    *vs_key = *ps_key = 0;
    src.reflected = false;
    src.vs_fetches.clear();
    src.fix_pointers();
    const ShaderPackIndex* index = options_.shader_pack.get();
    const pso::D3D12GraphicsPsoDesc& d = src.desc;
    if (index == nullptr || d.vs == 0 || d.ds != 0 || d.hs != 0 || d.gs != 0) {
        return false;
    }
    auto key_for = [&](uint64_t dxil, const NativeStageRecord& native, PackStage stage, uint64_t* key) {
        for (uint64_t k : {native.identity != 0 ? native.code_identity : 0, dxil}) {
            auto it = k != 0 ? index->find(k) : index->end();
            if (it != index->end() && it->second == stage) {
                *key = k;
                return true;
            }
        }
        return false;
    };
    if (!key_for(d.vs, src.native_vs, PackStage::Vertex, vs_key) ||
        (d.ps != 0 && !key_for(d.ps, src.native_ps, PackStage::Fragment, ps_key))) {
        *vs_key = *ps_key = 0;
        return false;
    }
    // Reflection join (G62): when every stage has reflection, the vertex attributes and the
    // pipeline layout come from it; a pipeline that cannot be joined is not resolved.
    const StageReflectionIndex* refl = stage_reflection();
    const StageReflection* vs_refl = nullptr;
    const StageReflection* ps_refl = nullptr;
    if (refl != nullptr) {
        auto vit = refl->find(*vs_key);
        auto pit = d.ps != 0 ? refl->find(*ps_key) : refl->end();
        vs_refl = vit != refl->end() ? &vit->second : nullptr;
        ps_refl = pit != refl->end() ? &pit->second : nullptr;
        if (d.ps != 0 && (vs_refl == nullptr) != (ps_refl == nullptr)) {
            vs_refl = ps_refl = nullptr;  // only one stage reflected: keep the conventions for both
        }
    }
    bridge::PipelineLayoutDesc reflected_layout;
    if (vs_refl != nullptr) {
        std::string report;
        bool ok = static_cast<bool>(src.root_signature);
        if (!ok) {
            report = "no root signature\n";
        }
        std::vector<pso::VertexInputFetch> fetches;
        if (ok) {
            JoinStats join_stats;
            std::vector<ReflectedInputSemantic> vs_sem;
            dxbc_isg::global_cache().lookup(d.vs, &vs_sem);
            ok = join_vertex_inputs(*vs_refl, src.input.data(), static_cast<uint32_t>(src.input.size()), &fetches,
                                    &report, &join_stats, vs_sem.data(), static_cast<uint32_t>(vs_sem.size()));
            std::vector<ReflectedStageRef> stages{{GpuShaderStageBits::Vertex, vs_refl}};
            if (ps_refl != nullptr) {
                stages.push_back({GpuShaderStageBits::Fragment, ps_refl});
            }
            ok = join_pipeline_layout(src.root_signature->signature().desc(), /*compute=*/false, stages,
                                      &reflected_layout, &report, &join_stats,
                                      JoinOptions{options_.bridge.binding_arrays}) && ok;
            count_work(Work::ReflectionLaneIndexedUnbound, join_stats.lane_indexed_bindings);
            if (ok) {
                count_work(Work::ReflectionTableSlotsOutsideRs, join_stats.table_slots_outside_rs);
                count_work(Work::ReflectionRootDescriptorTables, join_stats.root_descriptor_tables);
                count_work(Work::ReflectionVertexInputsDefaulted, join_stats.vertex_inputs_defaulted);
                count_work(Work::ReflectionUnresolvedBindings, join_stats.unresolved_bindings);
            }
        }
        if (!ok) {
            const uint64_t rs_hash = src.root_signature ? src.root_signature->signature().hash() : 0;
            std::lock_guard<std::mutex> lock(pack_mutex_);
            if (reflection_failures_.insert({*vs_key, *ps_key, rs_hash}).second) {
                char head[96];
                std::snprintf(head, sizeof(head), "d3d12_xs: reflection join failed (vertex 0x%016" PRIx64
                              ", pixel 0x%016" PRIx64 "):\n", *vs_key, *ps_key);
                os::log(std::string(head) + report);
            }
            *vs_key = *ps_key = 0;
            return false;
        }
        src.vs_fetches = std::move(fetches);
        src.reflected = true;
        src.fix_pointers();
    }
    std::lock_guard<std::mutex> lock(pack_mutex_);
    auto module_for = [&](uint64_t key, GpuShaderStage stage) { return pack_module_locked(key, stage); };
    pipeline_prewarm().note_title_pipeline(kPrewarmKindGraphics, *vs_key, d.ps != 0 ? *ps_key : 0);
    register_shader_module(d.vs, module_for(*vs_key, GpuShaderStage::Vertex));
    pipeline_draw_table().note_alias(d.vs, *vs_key);  // --watch-pipeline takes either identity
    if (d.ps != 0) {
        register_shader_module(d.ps, module_for(*ps_key, GpuShaderStage::Fragment));
        pipeline_draw_table().note_alias(d.ps, *ps_key);
    }
    if (src.root_signature && pack_layouts_.insert({d.vs, d.ps}).second) {
        bridge_->register_pipeline_layout(d.vs, d.ps,
                                          src.reflected ? std::move(reflected_layout)
                                                        : layout_from_root_signature(src.root_signature->signature().desc()));
    }
    return true;
}

HResult Device::create_graphics_pso_from(GraphicsPsoSource source, const Guid& riid, OutPtr out) {
    auto src = std::make_unique<GraphicsPsoSource>(source);  // copy: fixes the internal pointers
    const com::Ref<RootSignature>& rs = src->root_signature;
    pso::D3D12GraphicsPsoDesc& d = src->desc;
    d.root_signature_id = rs ? static_cast<uint32_t>(rs->signature().hash()) : 0u;
    resolve_with_pack(*src, &src->pack_vs_key, &src->pack_ps_key);
    auto state = com::create_object<PipelineState>(com::implements(kID3D12PipelineState), device_ref(this), rs);
    if (!state) {
        return kEOutOfMemory;
    }
    state->initialize_guest_payload();
    state->graphics_ = bridge_->create_graphics_pipeline_state(d, rs ? &rs->signature() : nullptr);
    if (eager_pso::enabled()) {
        bridge_->emit_eager_pipeline(*state->graphics_, [this](CommandEncoder& enc) { submit(enc); });
    }
    state->identities_ = {d.vs, d.ps};
    state->resolved_ = (state->graphics_->diagnostics() & bridge::BridgeDiag::UnknownShaderModule) == 0;
    if (!state->resolved_) {
        if (d.vs != 0 && !shader_known(d.vs)) {
            note_unresolved_shader(d.vs, ShaderStage::Vertex);
        }
        if (d.ps != 0 && !shader_known(d.ps)) {
            note_unresolved_shader(d.ps, ShaderStage::Pixel);
        }
    }
    if (dump_) {
        state->dump_index_ = dump_->pipeline(*src, src->vs_digest, src->ps_digest, rs.get(),
                                             rs ? &rs->signature().desc() : nullptr);
    }
    state->source_ = std::move(src);
    return hand_out(std::move(state), riid, out);
}

bool Device::mesh_pipelines_possible() const {
    std::call_once(mesh_possible_once_, [this] {
        const ShaderPackIndex* pack = options_.shader_pack.get();
        const StageReflectionIndex* refl = stage_reflection();
        if (pack == nullptr || refl == nullptr) {
            return;
        }
        for (const auto& [key, r] : *refl) {
            if (!r.has_mesh_output) {
                continue;
            }
            const auto it = pack->find(key);
            if (it != pack->end() && it->second == PackStage::Compute) {
                mesh_possible_ = true;
                return;
            }
        }
    });
    return mesh_possible_;
}

HResult Device::create_mesh_pso(const GuestGraphicsPipelineStateDesc& g, const GuestShaderBytecode& ms,
                                bool amplification, const Guid& riid, OutPtr out, const GuestShaderBytecode& as) {
    com::Ref<RootSignature> rs = root_signature_ref(g.pRootSignature);
    // Record MS+PS and AS+MS+PS pipelines into pg6_dump/manifest.json (with full rtv_formats /
    // dsv_format and embedded native stages) before amplification or shader-pack early returns.
    MeshPsoDumpCapture cap = capture_mesh_pso_for_dump(*this, g, ms, as, amplification, rs.get());
    const auto placeholder = [&](const char* reason) {
        count(xbox::Counter::PlaceholderPipelineStates);
        return create_placeholder_pso(reason, riid, out, amplification, cap.dump_index);
    };
    if (amplification) {
        count_work(Work::AmplificationPipelineStates);
        return placeholder("amplification shaders");
    }
    const ShaderPackIndex* pack = options_.shader_pack.get();
    const StageReflectionIndex* refl = stage_reflection();
    if (pack == nullptr || refl == nullptr || !rs || g.NumRenderTargets > 8) {
        return placeholder("mesh shaders (no shader pack, reflection or root signature)");
    }
    // Fast gate: when the shader pack + reflection sidecar contain zero mesh-compute stages,
    // return a placeholder immediately before reading, hashing, or inflating MS/PS bytecodes
    // (avoids multi-second CPU stalls on 512+ mesh PSO waves during boot).
    if (!cap.captured && ms.pShaderBytecode != 0 && ms.BytecodeLength != 0 &&
        ms.BytecodeLength <= kMaxShaderBytes && !mesh_pipelines_possible()) {
        return placeholder("mesh shaders (no mesh compute translation in the pack)");
    }
    if (!cap.captured) {
        cap.ms_read_ok = read_guest_shader(*this, ms, "MS", &cap.ms_id, &cap.ms_digest, &cap.embedded_ms,
                                           xbox::EmbeddedStage::Ms);
    }
    if (!cap.ms_read_ok || cap.ms_id == 0) {
        return placeholder("mesh shaders (unreadable stage)");
    }
    const uint64_t ms_id = cap.ms_id;
    // Resolve MS first so an MS pack/reflection miss skips reading/inflating the PS container.
    const uint64_t ms_key = find_mesh_stage_pack_key(*this, *pack, cap.ms_digest, ms_id, bridge::kMeshComputeKeySalt,
                                                     PackStage::Compute, cap.embedded_ms);
    const auto ms_refl = ms_key != 0 ? refl->find(ms_key) : refl->end();
    if (!cap.captured && (ms_key == 0 || ms_refl == refl->end() || !ms_refl->second.has_mesh_output)) {
        return placeholder(ms_key == 0                        ? "mesh shaders (no mesh compute translation in the pack)"
                           : ms_refl == refl->end()           ? "mesh shaders (no reflection for the mesh compute stage)"
                                                              : "mesh shaders (reflection without mesh_output)");
    }
    if (!cap.captured) {
        cap.ps_read_ok = read_guest_shader(*this, g.PS, "PS", &cap.ps_id, &cap.ps_digest, &cap.embedded_ps,
                                           xbox::EmbeddedStage::Ps);
    }
    if (!cap.ps_read_ok) {
        return placeholder("mesh shaders (unreadable stage)");
    }
    const uint64_t ps_id = cap.ps_id;
    const uint64_t ps_key = ps_id != 0 ? find_mesh_stage_pack_key(*this, *pack, cap.ps_digest, ps_id, 0,
                                                                  PackStage::Fragment, cap.embedded_ps)
                                       : 0;
    if (ms_key == 0 || ms_refl == refl->end() || !ms_refl->second.has_mesh_output || (ps_id != 0 && ps_key == 0)) {
        // The reason names the missing piece (the text is the deduplication key of the notice).
        return placeholder(ms_key == 0                         ? "mesh shaders (no mesh compute translation in the pack)"
                           : ms_refl == refl->end()            ? "mesh shaders (no reflection for the mesh compute stage)"
                           : !ms_refl->second.has_mesh_output  ? "mesh shaders (reflection without mesh_output)"
                                                               : "mesh shaders (no pixel stage translation in the pack)");
    }
    const bridge::MeshOutputLayout output = ms_refl->second.mesh_output;
    // Layouts: the mesh stage's from its reflection (graphics user data, compute visibility); the
    // draw's from the pixel stage's reflection, or the root-signature convention without one.
    std::string report;
    bridge::PipelineLayoutDesc stage_layout;
    const bool ms_ok = join_pipeline_layout(rs->signature().desc(), /*compute=*/false,
                                            {{GpuShaderStageBits::Compute, &ms_refl->second}}, &stage_layout, &report,
                                            nullptr, JoinOptions{options_.bridge.binding_arrays, kMeshUserDataBase});
    bridge::PipelineLayoutDesc draw_layout;
    const auto ps_refl = ps_key != 0 ? refl->find(ps_key) : refl->end();
    bool ps_ok = true;
    if (ms_ok && ps_id == 0) {
        // Depth-only / shadow mesh pass: draw_vs only reads @group(3) mesh output and binds
        // nothing from the root signature (one empty group keeps plans_ non-empty for extend()).
        draw_layout.groups.resize(1);
    } else if (ms_ok && ps_refl != refl->end()) {
        ps_ok = join_pipeline_layout(rs->signature().desc(), /*compute=*/false,
                                     {{GpuShaderStageBits::Fragment, &ps_refl->second}}, &draw_layout, &report, nullptr,
                                     JoinOptions{options_.bridge.binding_arrays});
    } else if (ms_ok) {
        draw_layout = layout_from_root_signature(rs->signature().desc());
    }
    const bool stage_groups_overflow = stage_layout.groups.size() > bridge::kMeshOutputGroup;
    const bool draw_groups_overflow = draw_layout.groups.size() > bridge::kMeshOutputGroup;
    if (!ms_ok || !ps_ok || stage_groups_overflow || draw_groups_overflow) {
        const uint64_t rs_hash = rs->signature().hash();
        bool first_failure = false;
        {
            std::lock_guard<std::mutex> lock(pack_mutex_);
            first_failure = reflection_failures_.insert({ms_key, ps_key, rs_hash}).second;
        }
        if (first_failure) {
            char head[160];
            if (ps_key != 0) {
                std::snprintf(head, sizeof(head),
                              "d3d12_xs: mesh pipeline layout join failed (mesh 0x%016" PRIx64
                              ", ps 0x%016" PRIx64 "):\n",
                              ms_key, ps_key);
            } else {
                std::snprintf(head, sizeof(head),
                              "d3d12_xs: mesh pipeline layout join failed (mesh 0x%016" PRIx64 "):\n", ms_key);
            }
            if (report.empty() && (stage_groups_overflow || draw_groups_overflow)) {
                if (stage_groups_overflow) {
                    report += "mesh stage layout uses " + std::to_string(stage_layout.groups.size()) +
                              " bind groups (max " + std::to_string(bridge::kMeshOutputGroup) + ")\n";
                }
                if (draw_groups_overflow) {
                    report += "ps stage layout uses " + std::to_string(draw_layout.groups.size()) +
                              " bind groups (max " + std::to_string(bridge::kMeshOutputGroup) + ")\n";
                }
            }
            os::log(std::string(head) + report);
        }
        return placeholder("mesh shaders (pipeline layout)");
    }
    const uint64_t stage_identity = ms_key;  // the module's own pack key (find_mesh_stage_pack_key)
    bridge::MeshInterstageRemap mesh_remap{};
    const auto* remap_ptr = (ps_id != 0 && bridge::build_mesh_interstage_remap(cap.embedded_ms.stage_params.data(), cap.embedded_ms.stage_param_count, cap.embedded_ps.stage_params.data(), cap.embedded_ps.stage_param_count, output.vertex_words >= 4 ? (output.vertex_words - 4u) / 4u : 0u, &mesh_remap)) ? &mesh_remap : nullptr;
    const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(output, remap_ptr);
    {
        std::lock_guard<std::mutex> lock(pack_mutex_);
        const auto module_for = [&](uint64_t key, GpuShaderStage stage, const std::string& code) {
            return module_locked(key, stage, code);
        };
        register_shader_module(stage_identity, module_for(ms_key, GpuShaderStage::Compute, pack_key_code(ms_key)));
        pipeline_draw_table().note_alias(ms_id, ms_key);
        register_shader_module(draw_vs, module_for(draw_vs, GpuShaderStage::Vertex, bridge::mesh_draw_vertex_wgsl(output, remap_ptr)));
        bridge_->register_mesh_draw_vertex(draw_vs, output, remap_ptr);
        if (ps_id != 0) {
            register_shader_module(ps_id, module_for(ps_key, GpuShaderStage::Fragment,
                                                     pack_key_code(ps_key, pack_binding_shift(ps_key))));
            pipeline_draw_table().note_alias(ps_id, ps_key);
        }
        if (pack_layouts_.insert({stage_identity, 0}).second) {
            bridge_->register_pipeline_layout(stage_identity, 0, std::move(stage_layout));
        }
        if (pack_layouts_.insert({draw_vs, ps_id}).second) {
            bridge_->register_pipeline_layout(draw_vs, ps_id, std::move(draw_layout));
        }
    }
    pso::D3D12GraphicsPsoDesc d{};
    fill_mesh_graphics_desc(g, draw_vs, ps_id, static_cast<uint32_t>(rs->signature().hash()), &d);
    auto state = com::create_object<PipelineState>(com::implements(kID3D12PipelineState), device_ref(this), rs);
    if (!state) {
        return kEOutOfMemory;
    }
    state->initialize_guest_payload();
    state->mesh_ = bridge_->create_mesh_pipeline_state(d, stage_identity, output, &rs->signature());
    state->identities_ = {ms_id, ps_id};
    state->dump_index_ = cap.dump_index;
    state->resolved_ = (state->mesh_->diagnostics() &
                        (bridge::BridgeDiag::UnknownShaderModule | bridge::BridgeDiag::MissingPipelineLayout)) == 0;
    count(xbox::Counter::MeshPipelineStates);
    return hand_out(std::move(state), riid, out);
}

HResult Device::create_placeholder_pso(const std::string& reason, const Guid& riid, OutPtr out, bool amplification,
                                       uint32_t dump_index) {
    auto state = com::create_object<PipelineState>(com::implements(kID3D12PipelineState), device_ref(this),
                                                   com::Ref<RootSignature>{});
    if (!state) {
        return kEOutOfMemory;
    }
    state->initialize_guest_payload();
    state->unsupported_ = reason;
    state->amplification_ = amplification;
    state->dump_index_ = dump_index;
    note_bad_argument("pipeline state not supported (" + reason + "): draws with it are skipped");
    return hand_out(std::move(state), riid, out);
}

bool Device::read_native_stage(const xbox::NativeStage& s, bool index, NativeStageRecord* out, bool pixel,
                               bool layout_b) {
    *out = NativeStageRecord{};
    if (!s.present()) {
        return true;
    }
    std::vector<uint8_t> code(static_cast<size_t>(s.code.size));
    std::vector<uint8_t> meta(static_cast<size_t>(s.metadata.size));
    if (!com::read_guest(s.code.address, code.data(), code.size()) ||
        !com::read_guest(s.metadata.address, meta.data(), meta.size())) {
        note_bad_argument("CreatePipelineState (native): unreadable stage at " + hex(s.code.address));
        return false;
    }
    out->identity = native_stage_identity(code.data(), code.size(), meta.data(), meta.size());
    out->code_identity = shader_identity(code.data(), code.size());
    out->code_bytes = static_cast<uint32_t>(code.size());
    out->metadata_bytes = static_cast<uint32_t>(meta.size());
    note_shader_size(out->identity, code.size());
    if (dump_) {
        dump_->native_stage(out->code_identity, out->identity, pixel, layout_b, code.data(), code.size(), meta.data(),
                            meta.size());
    }
    if (!index) {
        return true;
    }
    std::lock_guard<std::mutex> lock(shader_mutex_);
    if (!indexed_native_.insert(out->identity).second) {
        return true;
    }
    static const DxilDigest kZero{};
    for (size_t o = xbox::kNativeDigestFirst; o + 16 <= meta.size(); o += xbox::kNativeDigestStride) {
        DxilDigest d;
        std::memcpy(d.data(), meta.data() + o, 16);
        if (d != kZero) {
            native_by_digest_.emplace(d, *out);
        }
    }
    if (meta.size() >= 28) {
        DxilDigest d;
        std::memcpy(d.data(), meta.data() + meta.size() - 28, 16);
        if (d != kZero) {
            native_by_digest_.emplace(d, *out);
        }
    }
    return true;
}

bool Device::find_native_stage(const DxilDigest& digest, NativeStageRecord* out) const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return native_by_digest_.find_and_touch(digest, out);
}

size_t Device::native_index_size() const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return indexed_native_.size();
}

size_t Device::native_by_digest_size() const {
    std::lock_guard<std::mutex> lock(shader_mutex_);
    return native_by_digest_.size();
}

bool Device::find_cached_embedded_native(uint64_t identity, uint8_t want, NativeStageRecord* out) const {
    if (identity == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(shader_mutex_);
    const auto it = embedded_native_cache_.find(EmbeddedCacheKey{identity, want});
    if (it == embedded_native_cache_.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

void Device::cache_embedded_native(uint64_t identity, uint8_t want, const NativeStageRecord& record) {
    if (identity == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(shader_mutex_);
    if (embedded_native_cache_.size() < kMaxEmbeddedNativeCache) {
        embedded_native_cache_.emplace(EmbeddedCacheKey{identity, want}, record);
    }
}

HResult Device::create_native_pso(const xbox::NativePipeline& pipeline, const Guid& riid, OutPtr out) {
    com::Ref<RootSignature> rs = root_signature_ref(pipeline.root_signature);
    if (pipeline.root_signature != 0 && !rs) {
        note_bad_argument("CreatePipelineState (native): invalid root signature " + hex(pipeline.root_signature));
        return kEInvalidArg;
    }
    auto native = std::make_unique<PipelineState::Native>();
    native->layout = pipeline;
    native->header.resize(static_cast<size_t>(pipeline.header.size));
    if (!com::read_guest(pipeline.header.address, native->header.data(), native->header.size())) {
        note_bad_argument("CreatePipelineState (native): unreadable header record at " + hex(pipeline.header.address));
        return kEInvalidArg;
    }
    NativeStageRecord vs, ps;
    if (!read_native_stage(pipeline.vertex, false, &vs, false, pipeline.vertex_alt) ||
        !read_native_stage(pipeline.pixel, false, &ps, true, pipeline.vertex_alt)) {
        return kEInvalidArg;
    }
    native->vertex_identity = vs.identity;
    native->pixel_identity = ps.identity;
    native->vertex_code_identity = vs.code_identity;
    native->pixel_code_identity = ps.code_identity;
    auto state = com::create_object<PipelineState>(com::implements(kID3D12PipelineState), device_ref(this), rs);
    if (!state) {
        return kEOutOfMemory;
    }
    state->initialize_guest_payload();
    state->identities_ = {native->vertex_identity, native->pixel_identity};
    state->unsupported_ = "console-native pipeline: GPU machine code and a register-state record, not translated";
    note_native_stages(native->vertex_identity, native->pixel_identity);
    state->native_ = std::move(native);
    return hand_out(std::move(state), riid, out);
}

HResult Device::CreateComputePipelineState(uint64_t desc_va, const Guid& riid, OutPtr out) {
    os::win32::HostStallScope stall;  // pipeline/shader builds can block the guest thread
    GuestComputePipelineStateDesc g{};
    if (desc_va == 0 || !com::read_guest(desc_va, g)) {
        note_bad_argument("CreateComputePipelineState: unreadable descriptor");
        return kEInvalidArg;
    }
    return create_compute_pso(g, riid, out);
}

HResult Device::create_compute_pso(const GuestComputePipelineStateDesc& g, const Guid& riid, OutPtr out) {
    com::Ref<RootSignature> rs = root_signature_ref(g.pRootSignature);
    if (g.pRootSignature != 0 && !rs) {
        note_bad_argument("CreateComputePipelineState: invalid root signature " + hex(g.pRootSignature));
        return kEInvalidArg;
    }
    pso::D3D12ComputePsoDesc d{};
    DxilDigest cs_digest{};
    NativeStageRecord embedded_cs;
    if (!read_guest_shader(*this, g.CS, "CS", &d.cs, &cs_digest, &embedded_cs, xbox::EmbeddedStage::Cs)) {
        return kEInvalidArg;
    }
    if (d.cs == 0) {
        note_bad_argument("CreateComputePipelineState: no compute shader");
        return kEInvalidArg;
    }
    NativeStageRecord native_cs{};
    static const DxilDigest kZero{};
    if (native_index_size() != 0 && cs_digest != kZero) {
        count(find_native_stage(cs_digest, &native_cs) ? xbox::Counter::DxilStagesJoined
                                                       : xbox::Counter::DxilStagesNotJoined);
    }
    if (native_cs.identity == 0 && embedded_cs.identity != 0) {
        native_cs = embedded_cs;
        count(xbox::Counter::DxilStagesEmbeddedNative);
    }
    if (const ShaderPackIndex* pack = options_.shader_pack.get(); pack != nullptr) {
        uint64_t pack_key = 0;
        for (uint64_t k : {native_cs.identity != 0 ? native_cs.code_identity : uint64_t{0}, d.cs}) {
            auto it = k != 0 ? pack->find(k) : pack->end();
            if (it != pack->end() && it->second == PackStage::Compute) {
                pack_key = k;
                break;
            }
        }
        // Reflection join (G62) for the compute stage.
        bridge::PipelineLayoutDesc reflected_layout;
        bool reflected = false;
        if (const StageReflectionIndex* refl = stage_reflection(); refl != nullptr && pack_key != 0) {
            if (auto rit = refl->find(pack_key); rit != refl->end()) {
                std::string report;
                JoinStats join_stats;
                const bool ok = static_cast<bool>(rs) &&
                                join_pipeline_layout(rs->signature().desc(), /*compute=*/true,
                                                     {{GpuShaderStageBits::Compute, &rit->second}}, &reflected_layout,
                                                     &report, &join_stats,
                                                     JoinOptions{options_.bridge.binding_arrays});
                count_work(Work::ReflectionLaneIndexedUnbound, join_stats.lane_indexed_bindings);
                if (ok) {
                    reflected = true;
                    count_work(Work::ReflectionTableSlotsOutsideRs, join_stats.table_slots_outside_rs);
                    count_work(Work::ReflectionRootDescriptorTables, join_stats.root_descriptor_tables);
                    count_work(Work::ReflectionUnresolvedBindings, join_stats.unresolved_bindings);
                } else {
                    const uint64_t rs_hash = rs ? rs->signature().hash() : 0;
                    std::lock_guard<std::mutex> lock(pack_mutex_);
                    if (reflection_failures_.insert({pack_key, 0, rs_hash}).second) {
                        char head[80];
                        std::snprintf(head, sizeof(head), "d3d12_xs: reflection join failed (compute 0x%016" PRIx64 "):\n",
                                      pack_key);
                        os::log(std::string(head) + (rs ? report : std::string("no root signature\n")));
                    }
                    pack_key = 0;  // not resolved: dispatches with it are skipped
                }
            }
        }
        if (pack_key != 0) {
            std::lock_guard<std::mutex> lock(pack_mutex_);
            const uint32_t module_id = pack_module_locked(pack_key, GpuShaderStage::Compute);
            pipeline_prewarm().note_title_pipeline(kPrewarmKindCompute, pack_key, 0);
            register_shader_module(d.cs, module_id);
            pipeline_draw_table().note_alias(d.cs, pack_key);
            if (rs && pack_layouts_.insert({d.cs, 0}).second) {
                bridge::PipelineLayoutDesc layout =
                    reflected ? std::move(reflected_layout) : layout_from_root_signature(rs->signature().desc());
                for (bridge::GroupLayoutDesc& group : layout.groups) {
                    for (bridge::LayoutBinding& b : group.bindings) {
                        b.entry.visibility = GpuShaderStageBits::Compute;
                    }
                }
                bridge_->register_pipeline_layout(d.cs, 0, std::move(layout));
            }
        }
    }
    d.root_signature_id = rs ? static_cast<uint32_t>(rs->signature().hash()) : 0u;
    auto state = com::create_object<PipelineState>(com::implements(kID3D12PipelineState), device_ref(this), rs);
    if (!state) {
        return kEOutOfMemory;
    }
    state->initialize_guest_payload();
    state->compute_ = bridge_->create_compute_pipeline_state(d, rs ? &rs->signature() : nullptr);
    if (eager_pso::enabled()) {
        bridge_->emit_eager_pipeline(*state->compute_, [this](CommandEncoder& enc) { submit(enc); });
    }
    state->identities_ = {d.cs};
    state->resolved_ = (state->compute_->diagnostics() & bridge::BridgeDiag::UnknownShaderModule) == 0;
    if (!state->resolved_ && !shader_known(d.cs)) {
        note_unresolved_shader(d.cs, ShaderStage::Compute);
    }
    if (dump_) {
        state->dump_index_ = dump_->compute_pipeline(
            d.cs, cs_digest, native_cs.code_identity, native_cs.identity,
            embedded_cs.identity != 0 ? embedded_cs.code_identity : 0, rs.get(), rs ? &rs->signature().desc() : nullptr);
    }
    return hand_out(std::move(state), riid, out);
}

// ---------------------------------------------------------------------------------------------
// Vtables
// ---------------------------------------------------------------------------------------------

namespace {

using ResM = Methods<IResourceHost>;
constexpr com::MethodDesc kResourceMethods[] = {
    ResM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),
    ResM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),
    ResM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),
    ResM::method<&IObjectHost::SetName>("SetName"),
    ResM::method<&IDeviceChildHost::GetDevice>("GetDevice"),
    ResM::method<&IResourceHost::Map>("Map"),                                   // 8
    ResM::method<&IResourceHost::Unmap>("Unmap"),                               // 9
    ResM::sret<&IResourceHost::GetDesc>("GetDesc"),                             // 10
    ResM::method<&IResourceHost::GetGPUVirtualAddress>("GetGPUVirtualAddress"), // 11
    ResM::method<&IResourceHost::WriteToSubresource>("WriteToSubresource"),     // 12
    ResM::method<&IResourceHost::ReadFromSubresource>("ReadFromSubresource"),   // 13
    ResM::method<&IResourceHost::GetHeapProperties>("GetHeapProperties"),       // 14
    ResM::stub("GetProtectedResourceSession"),                                  // 15 (ID3D12Resource1)
    ResM::sret<&IResourceHost::GetDesc1>("GetDesc1"),                           // 16 (ID3D12Resource2)
};
constexpr Guid kResourceIids[] = {
    IID_ID3D12Object, IID_ID3D12DeviceChild, IID_ID3D12Pageable,
    com::make_guid("9d5e227a-4430-4161-88b3-3eca6bb16e19"),  // ID3D12Resource1
    com::make_guid("be36ec3b-ea85-4aeb-a45a-e9d76404a495"),  // ID3D12Resource2
};

using HeapObjM = Methods<IHeapHost>;
constexpr com::MethodDesc kHeapMethods[] = {
    HeapObjM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),
    HeapObjM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),
    HeapObjM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),
    HeapObjM::method<&IObjectHost::SetName>("SetName"),
    HeapObjM::method<&IDeviceChildHost::GetDevice>("GetDevice"),
    HeapObjM::sret<&IHeapHost::GetDesc>("GetDesc"),  // 8
};
constexpr Guid kHeapIids[] = {IID_ID3D12Object, IID_ID3D12DeviceChild, IID_ID3D12Pageable,
                              com::make_guid("572f7389-2168-49e3-9693-d6df5871bf6d")};  // ID3D12Heap1

using PsoM = Methods<IPipelineStateHost>;
constexpr com::MethodDesc kPipelineStateMethods[] = {
    PsoM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),
    PsoM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),
    PsoM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),
    PsoM::method<&IObjectHost::SetName>("SetName"),
    PsoM::method<&IDeviceChildHost::GetDevice>("GetDevice"),
    PsoM::method<&IPipelineStateHost::GetCachedBlob>("GetCachedBlob"),  // 8
};
constexpr Guid kPageable[] = {IID_ID3D12Object, IID_ID3D12DeviceChild, IID_ID3D12Pageable};

constexpr com::InterfaceOptions opts(uint32_t slots, std::span<const Guid> extra) {
    com::InterfaceOptions o;
    o.slot_count = slots;
    o.policy = com::SlotPolicy::ReturnNotImpl;
    o.extra_iids = extra;
    return o;
}

}  // namespace

const com::Interface<IResourceHost> kID3D12Resource = com::declare_interface<IResourceHost>(
    "ID3D12Resource", IID_ID3D12Resource, kResourceMethods, opts(24, kResourceIids));
const com::Interface<IHeapHost> kID3D12Heap =
    com::declare_interface<IHeapHost>("ID3D12Heap", IID_ID3D12Heap, kHeapMethods, opts(16, kHeapIids));
const com::Interface<IPipelineStateHost> kID3D12PipelineState = com::declare_interface<IPipelineStateHost>(
    "ID3D12PipelineState", IID_ID3D12PipelineState, kPipelineStateMethods, opts(16, kPageable));

bool va_watch_resource(const char* kind, const Resource* r, const std::string& detail, uint64_t handle) {
    if (r == nullptr || !va_watch::active()) {
        return false;
    }
    const uint64_t size = r->is_buffer() ? r->desc().Width : committed_memory_size(r->desc());
    const uint64_t va = r->is_buffer() ? r->gpu_va() : r->descriptor_va();
    if (!va_watch::touch(kind, va, size, "resource id " + std::to_string(r->id()) + ", " + detail)) {
        return false;
    }
    va_watch::watch_handle(handle, va);
    return true;
}

}  // namespace playgta6::gpu::d3d12_guest
