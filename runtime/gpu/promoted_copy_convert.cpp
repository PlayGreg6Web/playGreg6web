#include "gpu/promoted_copy_convert.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>

#include "gpu/d3d12_guest_structs.h"

namespace playgta6::gpu::promoted_copy_convert {

namespace {

using D = pso::DxgiFormat;
using F = pso::WgpuTextureFormat;
using K = ConversionKind;

struct ConversionEntry {
    K kind;
    D from;
    F to;
    uint8_t src_bpp;
    uint8_t dst_bpp;
    uint8_t components;
};

constexpr ConversionEntry kEntries[] = {
    {K::None, D::UNKNOWN, F::Undefined, 0, 0, 0},
    {K::A8UnormToRgba8Unorm, D::A8_UNORM, F::Rgba8Unorm, 1, 4, 1},
    {K::B5G6R5UnormToRgba8Unorm, D::B5G6R5_UNORM, F::Rgba8Unorm, 2, 4, 3},
    {K::B5G5R5A1UnormToRgba8Unorm, D::B5G5R5A1_UNORM, F::Rgba8Unorm, 2, 4, 4},
    {K::B4G4R4A4UnormToRgba8Unorm, D::B4G4R4A4_UNORM, F::Rgba8Unorm, 2, 4, 4},
    {K::R10G10B10_7E3_A2FloatToRgba16Float, D::R10G10B10_7E3_A2_FLOAT, F::Rgba16Float, 4, 8, 4},
    {K::R10G10B10_6E4_A2FloatToRgba16Float, D::R10G10B10_6E4_A2_FLOAT, F::Rgba16Float, 4, 8, 4},
    {K::R11G11B10FloatToRgba16Float, D::R11G11B10_FLOAT, F::Rgba16Float, 4, 8, 3},
    {K::R9G9B9E5SharedExpToRgba16Float, D::R9G9B9E5_SHAREDEXP, F::Rgba16Float, 4, 8, 3},
    {K::R8SnormToR16Float, D::R8_SNORM, F::R16Float, 1, 2, 1},
    {K::R8G8SnormToRg16Float, D::R8G8_SNORM, F::Rg16Float, 2, 4, 2},
    {K::R8G8B8A8SnormToRgba16Float, D::R8G8B8A8_SNORM, F::Rgba16Float, 4, 8, 4},
    {K::R16UnormToR32Float, D::R16_UNORM, F::R32Float, 2, 4, 1},
    {K::R16UnormToR16Float, D::R16_UNORM, F::R16Float, 2, 2, 1},
    {K::R16SnormToR32Float, D::R16_SNORM, F::R32Float, 2, 4, 1},
    {K::R16SnormToR16Float, D::R16_SNORM, F::R16Float, 2, 2, 1},
    {K::R16G16UnormToRg32Float, D::R16G16_UNORM, F::Rg32Float, 4, 8, 2},
    {K::R16G16UnormToRg16Float, D::R16G16_UNORM, F::Rg16Float, 4, 4, 2},
    {K::R16G16SnormToRg32Float, D::R16G16_SNORM, F::Rg32Float, 4, 8, 2},
    {K::R16G16SnormToRg16Float, D::R16G16_SNORM, F::Rg16Float, 4, 4, 2},
    {K::R16G16B16A16UnormToRgba32Float, D::R16G16B16A16_UNORM, F::Rgba32Float, 8, 16, 4},
    {K::R16G16B16A16UnormToRgba16Float, D::R16G16B16A16_UNORM, F::Rgba16Float, 8, 8, 4},
    {K::R16G16B16A16SnormToRgba32Float, D::R16G16B16A16_SNORM, F::Rgba32Float, 8, 16, 4},
    {K::R16G16B16A16SnormToRgba16Float, D::R16G16B16A16_SNORM, F::Rgba16Float, 8, 8, 4},
};

const ConversionEntry* entry_for(K kind) noexcept {
    const size_t i = static_cast<size_t>(kind);
    return (i > 0u && i < std::size(kEntries) && kEntries[i].kind == kind) ? &kEntries[i] : nullptr;
}

constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    return alignment == 0 ? value : (value + alignment - 1u) / alignment * alignment;
}

// IEEE 754 binary32 -> binary16 (round to nearest even).
uint16_t float_to_f16(float value) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp_raw = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp_raw == 0xFFu) {
        return mant == 0u ? static_cast<uint16_t>(sign | 0x7C00u)
                          : static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        ++half;
    }
    return static_cast<uint16_t>(sign | half);
}

// Lossless DXGI_FORMAT_R9G9B9E5_SHAREDEXP channel -> IEEE 754 binary16.
// Value = m9 * 2^(exp5 - 15 - 9); every representable value [0, 65408] is bit-exact in binary16.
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
        const uint32_t f16_exp = shifted_exp - 9u;
        const uint32_t f16_mant = (m9 & ((1u << msb) - 1u)) << (10u - msb);
        return static_cast<uint16_t>((f16_exp << 10) | f16_mant);
    }
    return static_cast<uint16_t>((m9 << exp5) & 0x3FFu);
}

// Lossless 10-bit Xbox unsigned float (7e3: mant_bits=7, bias=3; 6e4: mant_bits=6, bias=7) -> f16.
// Every non-zero 7e3 / 6e4 value is an exact normal binary16 (min 2^-9 / 2^-12 > 2^-14).
uint16_t decode_xbox_ufloat10_to_f16(uint32_t v, uint32_t mant_bits, uint32_t bias) noexcept {
    const uint32_t mant_mask = (1u << mant_bits) - 1u;
    const uint32_t e = v >> mant_bits;
    const uint32_t m = v & mant_mask;
    if (e > 0u) {
        return static_cast<uint16_t>(((e + 15u - bias) << 10) | (m << (10u - mant_bits)));
    }
    if (m == 0u) {
        return 0x0000u;
    }
    uint32_t msb = 0u;
    while ((m >> (msb + 1u)) != 0u) {
        ++msb;
    }
    const uint32_t exp = msb + 16u - bias - mant_bits;
    const uint32_t mant = (m & ((1u << msb) - 1u)) << (10u - msb);
    return static_cast<uint16_t>((exp << 10) | mant);
}

uint16_t snorm8_to_f16(uint8_t raw) noexcept {
    const float v = std::max(static_cast<float>(static_cast<int8_t>(raw)) / 127.0f, -1.0f);
    return float_to_f16(v);
}

}  // namespace

pso::FormatUsage format_usage_from_flags(uint32_t resource_flags) noexcept {
    if ((resource_flags & d3d12_guest::ResourceFlags::AllowDepthStencil) != 0u) {
        return pso::FormatUsage::DepthStencil;
    }
    if ((resource_flags & d3d12_guest::ResourceFlags::AllowRenderTarget) != 0u) {
        return pso::FormatUsage::RenderTarget;
    }
    return pso::FormatUsage::Sampled;
}

pso::WgpuTextureFormat resolve_wgpu_format(uint32_t dxgi_format, uint32_t resource_flags,
                                           pso::WgpuTextureFormat created_format, uint32_t features) noexcept {
    if (created_format != pso::WgpuTextureFormat::Undefined) {
        return created_format;
    }
    const pso::TextureFormatMapping m = pso::map_texture_format(
        static_cast<pso::DxgiFormat>(dxgi_format), format_usage_from_flags(resource_flags), features);
    return m.supported() ? m.format : pso::WgpuTextureFormat::Undefined;
}

ConversionSpec classify(pso::DxgiFormat from, pso::WgpuTextureFormat to) noexcept {
    for (size_t i = 1u; i < std::size(kEntries); ++i) {
        const ConversionEntry& e = kEntries[i];
        if (e.from == from && e.to == to) {
            return ConversionSpec{e.kind, e.src_bpp, e.dst_bpp};
        }
    }
    return {};
}

ConversionSpec classify(uint32_t dxgi_format, pso::WgpuTextureFormat to) noexcept {
    return classify(static_cast<pso::DxgiFormat>(dxgi_format), to);
}

bool convert_texels(ConversionKind kind, const uint8_t* src, size_t count, uint8_t* dst) noexcept {
    const ConversionEntry* entry = entry_for(kind);
    if (entry == nullptr || src == nullptr || dst == nullptr) {
        return false;
    }
    switch (kind) {
        case K::A8UnormToRgba8Unorm:
            return pso::widen_a8_texels(D::A8_UNORM, F::Rgba8Unorm, src, count, dst);
        case K::B5G6R5UnormToRgba8Unorm:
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
        case K::B5G5R5A1UnormToRgba8Unorm:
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
                dst[i * 4 + 3] = a1 != 0u ? 0xFFu : 0x00u;
            }
            return true;
        case K::B4G4R4A4UnormToRgba8Unorm:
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
        case K::R10G10B10_7E3_A2FloatToRgba16Float:
        case K::R10G10B10_6E4_A2FloatToRgba16Float: {
            static constexpr uint16_t kA2ToHalf[4] = {0x0000u, 0x3555u, 0x3955u, 0x3C00u};
            const uint32_t mant_bits = kind == K::R10G10B10_7E3_A2FloatToRgba16Float ? 7u : 6u;
            const uint32_t bias = kind == K::R10G10B10_7E3_A2FloatToRgba16Float ? 3u : 7u;
            for (size_t i = 0; i < count; ++i) {
                uint32_t px = 0;
                std::memcpy(&px, src + i * 4, 4);
                const uint16_t out[4] = {
                    decode_xbox_ufloat10_to_f16(px & 0x3FFu, mant_bits, bias),
                    decode_xbox_ufloat10_to_f16((px >> 10) & 0x3FFu, mant_bits, bias),
                    decode_xbox_ufloat10_to_f16((px >> 20) & 0x3FFu, mant_bits, bias),
                    kA2ToHalf[(px >> 30) & 0x3u],
                };
                std::memcpy(dst + i * 8, out, 8);
            }
            return true;
        }
        case K::R11G11B10FloatToRgba16Float:
            // Both 11-bit (6e5) and 10-bit (5e5) unsigned floats share binary16's 5-bit exponent
            // (bias 15), so shifting left by 4 / 5 bits is bit-exact across zero, subnormal,
            // normal, +Inf, and NaN values.
            for (size_t i = 0; i < count; ++i) {
                uint32_t px = 0;
                std::memcpy(&px, src + i * 4, 4);
                const uint16_t out[4] = {
                    static_cast<uint16_t>((px & 0x7FFu) << 4),
                    static_cast<uint16_t>(((px >> 11) & 0x7FFu) << 4),
                    static_cast<uint16_t>(((px >> 22) & 0x3FFu) << 5),
                    0x3C00u,  // 1.0f
                };
                std::memcpy(dst + i * 8, out, 8);
            }
            return true;
        case K::R9G9B9E5SharedExpToRgba16Float:
            for (size_t i = 0; i < count; ++i) {
                uint32_t px = 0;
                std::memcpy(&px, src + i * 4, 4);
                const uint32_t exp5 = (px >> 27) & 0x1Fu;
                const uint16_t out[4] = {
                    decode_r9e5_channel_to_f16(px & 0x1FFu, exp5),
                    decode_r9e5_channel_to_f16((px >> 9) & 0x1FFu, exp5),
                    decode_r9e5_channel_to_f16((px >> 18) & 0x1FFu, exp5),
                    0x3C00u,  // 1.0f
                };
                std::memcpy(dst + i * 8, out, 8);
            }
            return true;
        case K::R8SnormToR16Float:
        case K::R8G8SnormToRg16Float:
        case K::R8G8B8A8SnormToRgba16Float:
            for (size_t i = 0; i < count * entry->components; ++i) {
                const uint16_t h = snorm8_to_f16(src[i]);
                std::memcpy(dst + i * 2, &h, 2);
            }
            return true;
        default:
            return pso::convert_norm16_texels(entry->from, entry->to, src, count * entry->components, dst);
    }
}

bool convert_rows(ConversionKind kind, const uint8_t* src, size_t src_size, uint32_t width, uint32_t rows,
                  uint32_t slices, uint32_t src_pitch, uint64_t slice_pitch, std::vector<uint8_t>* out,
                  uint32_t* out_pitch) {
    const ConversionEntry* entry = entry_for(kind);
    if (entry == nullptr || src == nullptr || out == nullptr || out_pitch == nullptr ||
        width == 0u || rows == 0u || slices == 0u) {
        return false;
    }
    const uint64_t src_row_bytes = uint64_t{width} * entry->src_bpp;
    if (src_pitch < src_row_bytes) {
        return false;
    }
    if (rows > 1u && uint64_t{rows - 1u} > std::numeric_limits<uint64_t>::max() / src_pitch) {
        return false;
    }
    const uint64_t last_row_off = uint64_t{rows - 1u} * src_pitch;
    if (slices > 1u && slice_pitch > 0u &&
        uint64_t{slices - 1u} > std::numeric_limits<uint64_t>::max() / slice_pitch) {
        return false;
    }
    const uint64_t last_slice_off = uint64_t{slices - 1u} * slice_pitch;
    if (last_slice_off > src_size || last_row_off > src_size - last_slice_off ||
        src_row_bytes > src_size - last_slice_off - last_row_off) {
        return false;
    }
    const uint64_t dst_row_bytes = uint64_t{width} * entry->dst_bpp;
    const uint64_t pitch = align_up_u64(dst_row_bytes, 256u);
    if (pitch == 0u || pitch > UINT32_MAX) {
        return false;
    }
    const uint64_t total_rows = uint64_t{rows} * slices;
    if (total_rows > UINT32_MAX / pitch) {
        return false;
    }
    const size_t total_bytes = static_cast<size_t>(pitch * total_rows);
    const size_t pad_bytes = static_cast<size_t>(pitch - dst_row_bytes);
    out->resize(total_bytes);
    for (uint32_t z = 0; z < slices; ++z) {
        const uint8_t* slice_src = src + uint64_t{z} * slice_pitch;
        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t* dst_row = out->data() + (uint64_t{z} * rows + r) * pitch;
            if (!convert_texels(kind, slice_src + uint64_t{r} * src_pitch, width, dst_row)) {
                return false;
            }
            if (pad_bytes != 0u) {
                std::memset(dst_row + dst_row_bytes, 0, pad_bytes);
            }
        }
    }
    *out_pitch = static_cast<uint32_t>(pitch);
    return true;
}

}  // namespace playgta6::gpu::promoted_copy_convert
