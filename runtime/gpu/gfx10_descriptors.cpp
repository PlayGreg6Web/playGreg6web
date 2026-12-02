#include "gpu/gfx10_descriptors.h"

#include <algorithm>
#include <cmath>

namespace playgta6::gpu::gfx10 {

namespace {

constexpr uint32_t bits(uint32_t word, uint32_t shift, uint32_t width) noexcept {
    return (word >> shift) & ((width >= 32 ? 0u : (1u << width)) - 1u);
}

constexpr uint32_t field(uint32_t value, uint32_t shift, uint32_t width) noexcept {
    return (value & ((width >= 32 ? 0u : (1u << width)) - 1u)) << shift;
}

constexpr uint32_t sel_field(const Swizzle& s) noexcept {
    return field(s[0], 0, 3) | field(s[1], 3, 3) | field(s[2], 6, 3) | field(s[3], 9, 3);
}

Swizzle sel_from(uint32_t word3) noexcept {
    return Swizzle{static_cast<uint8_t>(bits(word3, 0, 3)), static_cast<uint8_t>(bits(word3, 3, 3)),
                   static_cast<uint8_t>(bits(word3, 6, 3)), static_cast<uint8_t>(bits(word3, 9, 3))};
}

constexpr bool valid_sels(uint32_t word3) noexcept {
    // Valid SQ_SEL_XYZW01 values are 0, 1, 4, 5, 6, 7 (bitmask 0xF3).
    return (((0xF3u >> (word3 & 7u)) & (0xF3u >> ((word3 >> 3) & 7u)) &
             (0xF3u >> ((word3 >> 6) & 7u)) & (0xF3u >> ((word3 >> 9) & 7u))) &
            1u) != 0u;
}

// IMG_FMT values that are reserved on gfx10 / gfx10.3 (gfx9_plus_merged_enum.h):
// 0, 78..127, 155, 294..511. Formats 285..293 are valid GFX10.3 / NV2X formats
// (285 = 7E3_FLOAT / Xbox R10G10B10_7E3_A2_FLOAT, 286..287 = YCBCR, 288..293 = MM_12_IN_16_*).
constexpr bool valid_image_format(uint32_t f) noexcept {
    if (f == 0u || f > 293u) {
        return false;
    }
    if (f >= 78u && f <= 127u) {
        return false;
    }
    return f != 155u;
}

constexpr bool valid_buffer_format(uint32_t f) noexcept {
    return f != 0u && f < 78u;
}

// ---- DXGI <-> hardware format table ----
struct FormatEntry {
    uint32_t dxgi;
    uint32_t hw;
    Swizzle sel;
};

constexpr Swizzle kXYZW = {Sel::X, Sel::Y, Sel::Z, Sel::W};
constexpr Swizzle kXYZ1 = {Sel::X, Sel::Y, Sel::Z, Sel::One};
constexpr Swizzle kXY01 = {Sel::X, Sel::Y, Sel::Zero, Sel::One};
constexpr Swizzle kX001 = {Sel::X, Sel::Zero, Sel::Zero, Sel::One};
constexpr Swizzle kY001 = {Sel::Y, Sel::Zero, Sel::Zero, Sel::One};
constexpr Swizzle k000X = {Sel::Zero, Sel::Zero, Sel::Zero, Sel::X};
constexpr Swizzle kZYXW = {Sel::Z, Sel::Y, Sel::X, Sel::W};
constexpr Swizzle kZYX1 = {Sel::Z, Sel::Y, Sel::X, Sel::One};

// Hardware format names list components from the most significant bits down (2_10_10_10 holds
// R in bits 0..9 and A in bits 30..31, i.e. DXGI R10G10B10A2); one-component reads use X.
// The first entry of a hardware format is the one dxgi_format() picks when selects do not match,
// and the first entry with matching selects wins otherwise: aliases (typeless, depth/stencil plane
// and Xbox formats) follow their canonical entry so reverse lookups keep the canonical format.
// Image formats >= 128 follow gfx10 IMG_FMT: 131 6E4_FLOAT, 132 5_9_9_9_FLOAT, 133 5_6_5_UNORM,
// 134 1_5_5_5_UNORM, 135 5_5_5_1_UNORM, 136 4_4_4_4_UNORM, 141 8_24_UNORM.
constexpr FormatEntry kFormats[] = {
    {2, 77, kXYZW},    // R32G32B32A32_FLOAT -> 32_32_32_32_FLOAT
    {3, 75, kXYZW},    // R32G32B32A32_UINT
    {4, 76, kXYZW},    // R32G32B32A32_SINT
    {1, 75, kXYZW},    // R32G32B32A32_TYPELESS (as UINT)
    {6, 74, kXYZ1},    // R32G32B32_FLOAT
    {7, 72, kXYZ1},    // R32G32B32_UINT
    {8, 73, kXYZ1},    // R32G32B32_SINT
    {5, 72, kXYZ1},    // R32G32B32_TYPELESS (as UINT)
    {10, 71, kXYZW},   // R16G16B16A16_FLOAT
    {11, 65, kXYZW},   // R16G16B16A16_UNORM
    {12, 69, kXYZW},   // R16G16B16A16_UINT
    {13, 66, kXYZW},   // R16G16B16A16_SNORM
    {14, 70, kXYZW},   // R16G16B16A16_SINT
    {9, 69, kXYZW},    // R16G16B16A16_TYPELESS (as UINT)
    {16, 64, kXY01},   // R32G32_FLOAT
    {17, 62, kXY01},   // R32G32_UINT
    {18, 63, kXY01},   // R32G32_SINT
    {15, 62, kXY01},   // R32G32_TYPELESS (as UINT)
    {24, 50, kXYZW},   // R10G10B10A2_UNORM -> 2_10_10_10_UNORM
    {25, 54, kXYZW},   // R10G10B10A2_UINT
    {23, 54, kXYZW},   // R10G10B10A2_TYPELESS (as UINT)
    {89, 50, kXYZW},   // R10G10B10_XR_BIAS_A2_UNORM (bits as 2_10_10_10_UNORM; no XR bias)
    {26, 36, kXYZ1},   // R11G11B10_FLOAT -> 10_11_11_FLOAT
    {28, 56, kXYZW},   // R8G8B8A8_UNORM -> 8_8_8_8_UNORM
    {29, 130, kXYZW},  // R8G8B8A8_UNORM_SRGB -> 8_8_8_8_SRGB
    {30, 60, kXYZW},   // R8G8B8A8_UINT
    {31, 57, kXYZW},   // R8G8B8A8_SNORM
    {32, 61, kXYZW},   // R8G8B8A8_SINT
    {27, 60, kXYZW},   // R8G8B8A8_TYPELESS (as UINT)
    {87, 56, kZYXW},   // B8G8R8A8_UNORM -> 8_8_8_8_UNORM read Z, Y, X, W
    {88, 56, kZYX1},   // B8G8R8X8_UNORM
    {91, 130, kZYXW},  // B8G8R8A8_UNORM_SRGB
    {93, 130, kZYX1},  // B8G8R8X8_UNORM_SRGB
    {90, 56, kZYXW},   // B8G8R8A8_TYPELESS (as UNORM)
    {92, 56, kZYX1},   // B8G8R8X8_TYPELESS (as UNORM)
    {34, 29, kXY01},   // R16G16_FLOAT
    {35, 23, kXY01},   // R16G16_UNORM
    {36, 27, kXY01},   // R16G16_UINT
    {37, 24, kXY01},   // R16G16_SNORM
    {38, 28, kXY01},   // R16G16_SINT
    {33, 27, kXY01},   // R16G16_TYPELESS (as UINT)
    {41, 22, kX001},   // R32_FLOAT
    {40, 22, kX001},   // D32_FLOAT
    {42, 20, kX001},   // R32_UINT
    {43, 21, kX001},   // R32_SINT
    {39, 20, kX001},   // R32_TYPELESS (as UINT)
    {21, 22, kX001},   // R32_FLOAT_X8X24_TYPELESS (depth plane)
    {20, 22, kX001},   // D32_FLOAT_S8X24_UINT (depth plane)
    {19, 22, kX001},   // R32G8X24_TYPELESS (depth plane)
    {45, 141, kX001},  // D24_UNORM_S8_UINT -> 8_24_UNORM (depth)
    {46, 141, kX001},  // R24_UNORM_X8_TYPELESS
    {44, 141, kX001},  // R24G8_TYPELESS (depth plane)
    {49, 14, kXY01},   // R8G8_UNORM
    {50, 18, kXY01},   // R8G8_UINT
    {51, 15, kXY01},   // R8G8_SNORM
    {52, 19, kXY01},   // R8G8_SINT
    {48, 18, kXY01},   // R8G8_TYPELESS (as UINT)
    {54, 13, kX001},   // R16_FLOAT
    {56, 7, kX001},    // R16_UNORM
    {55, 7, kX001},    // D16_UNORM
    {118, 7, kX001},   // D16_UNORM_S8_UINT (Xbox; depth plane)
    {119, 7, kX001},   // R16_UNORM_X8_TYPELESS (Xbox; depth plane)
    {57, 11, kX001},   // R16_UINT
    {58, 8, kX001},    // R16_SNORM
    {59, 12, kX001},   // R16_SINT
    {53, 11, kX001},   // R16_TYPELESS (as UINT)
    {61, 1, kX001},    // R8_UNORM
    {62, 5, kX001},    // R8_UINT
    {63, 2, kX001},    // R8_SNORM
    {64, 6, kX001},    // R8_SINT
    {60, 5, kX001},    // R8_TYPELESS (as UINT)
    {22, 5, kX001},    // X32_TYPELESS_G8X24_UINT (stencil plane -> 8_UINT)
    {47, 5, kX001},    // X24_TYPELESS_G8_UINT (stencil plane)
    {120, 5, kX001},   // X16_TYPELESS_G8_UINT (Xbox; stencil plane)
    {65, 1, k000X},    // A8_UNORM -> 8_UNORM read 0, 0, 0, X
    {67, 132, kXYZ1},  // R9G9B9E5_SHAREDEXP -> 5_9_9_9_FLOAT
    {85, 133, kZYX1},  // B5G6R5_UNORM -> 5_6_5_UNORM (X = bits 0..4 = B)
    {86, 134, kZYXW},  // B5G5R5A1_UNORM -> 1_5_5_5_UNORM
    {115, 136, kZYXW}, // B4G4R4A4_UNORM -> 4_4_4_4_UNORM (X = bits 0..3 = B)
    {71, 169, kXYZW},  // BC1_UNORM
    {72, 170, kXYZW},  // BC1_UNORM_SRGB
    {70, 169, kXYZW},  // BC1_TYPELESS
    {74, 171, kXYZW},  // BC2_UNORM
    {75, 172, kXYZW},  // BC2_UNORM_SRGB
    {73, 171, kXYZW},  // BC2_TYPELESS
    {77, 173, kXYZW},  // BC3_UNORM
    {78, 174, kXYZW},  // BC3_UNORM_SRGB
    {76, 173, kXYZW},  // BC3_TYPELESS
    {80, 175, kX001},  // BC4_UNORM
    {81, 176, kX001},  // BC4_SNORM
    {79, 175, kX001},  // BC4_TYPELESS
    {83, 177, kXY01},  // BC5_UNORM
    {84, 178, kXY01},  // BC5_SNORM
    {82, 177, kXY01},  // BC5_TYPELESS
    {95, 179, kXYZ1},  // BC6H_UF16
    {96, 180, kXYZ1},  // BC6H_SF16
    {94, 179, kXYZ1},  // BC6H_TYPELESS
    {98, 181, kXYZW},  // BC7_UNORM
    {99, 182, kXYZW},  // BC7_UNORM_SRGB
    {97, 181, kXYZW},  // BC7_TYPELESS
    // Xbox Series / GFX10.3 HDR & extended formats:
    // 116 R10G10B10_7E3_A2_FLOAT -> IMG_FMT_7E3_FLOAT (285)
    // 117 R10G10B10_6E4_A2_FLOAT -> IMG_FMT_6E4_FLOAT (131)
    // 189 R10G10B10_SNORM_A2_UNORM -> IMG_FMT_2_10_10_10_SNORM (51)
    // 190 R4G4_UNORM -> IMG_FMT_4_4_UNORM (137)
    {116, 285, kXYZW}, // R10G10B10_7E3_A2_FLOAT (Xbox HDR)
    {117, 131, kXYZW}, // R10G10B10_6E4_A2_FLOAT (Xbox HDR)
    {189, 51, kXYZW},  // R10G10B10_SNORM_A2_UNORM (Xbox)
    {190, 137, kXY01}, // R4G4_UNORM (Xbox)
    // Secondary packed depth/stencil & image-only GFX10 IMG_FMTs (reverse lookup only; canonical
    // encode entries above match first in hardware_format()): 142 8_24_UINT, 143 24_8_UNORM (24-bit
    // depth in Y [31:8], MSB-to-LSB), 144 24_8_UINT (8-bit stencil in X [7:0]), 145 X24_8_32_UINT,
    // 146 X24_8_32_FLOAT, 128 8_SRGB, 129 8_8_SRGB, 140 32_FLOAT_CLAMP.
    {47, 142, kY001},  // X24_TYPELESS_G8_UINT <- IMG_FMT_8_24_UINT (stencil in Y)
    {46, 143, kY001},  // R24_UNORM_X8_TYPELESS <- IMG_FMT_24_8_UNORM (24-bit depth in Y)
    {47, 144, kX001},  // X24_TYPELESS_G8_UINT <- IMG_FMT_24_8_UINT (8-bit stencil in X)
    {22, 145, kY001},  // X32_TYPELESS_G8X24_UINT <- IMG_FMT_X24_8_32_UINT (stencil in Y)
    {21, 146, kX001},  // R32_FLOAT_X8X24_TYPELESS <- IMG_FMT_X24_8_32_FLOAT
    {61, 128, kX001},  // R8_UNORM <- IMG_FMT_8_SRGB (no DXGI R8_SRGB)
    {49, 129, kXY01},  // R8G8_UNORM <- IMG_FMT_8_8_SRGB (no DXGI R8G8_SRGB)
    {41, 140, kX001},  // R32_FLOAT <- IMG_FMT_32_FLOAT_CLAMP
};

constexpr uint32_t kDxgiLutSize = 192u;
struct DxgiLutEntry {
    uint16_t hw = 0;
    Swizzle sel = {};
    uint8_t valid = 0;
};

constexpr std::array<DxgiLutEntry, kDxgiLutSize> build_dxgi_lut() noexcept {
    std::array<DxgiLutEntry, kDxgiLutSize> lut{};
    for (const FormatEntry& e : kFormats) {
        if (e.dxgi < kDxgiLutSize && lut[e.dxgi].valid == 0u) {
            lut[e.dxgi] = DxgiLutEntry{static_cast<uint16_t>(e.hw), e.sel, 1u};
        }
    }
    return lut;
}
constexpr auto kDxgiToHw = build_dxgi_lut();

constexpr uint32_t kHwLutSize = 294u;
constexpr uint32_t kMaxHwAlts = 3u;
struct HwLutEntry {
    uint16_t default_dxgi = 0;
    uint16_t default_sel = 0;
    uint16_t alt_dxgi[kMaxHwAlts] = {};
    uint16_t alt_sel[kMaxHwAlts] = {};
    uint8_t alt_count = 0;
};

constexpr std::array<HwLutEntry, kHwLutSize> build_hw_lut() noexcept {
    std::array<HwLutEntry, kHwLutSize> lut{};
    for (const FormatEntry& e : kFormats) {
        if (e.hw >= kHwLutSize) {
            continue;
        }
        HwLutEntry& dst = lut[e.hw];
        const uint16_t psel = static_cast<uint16_t>(sel_field(e.sel));
        if (dst.default_dxgi == 0u) {
            dst.default_dxgi = static_cast<uint16_t>(e.dxgi);
            dst.default_sel = psel;
        } else if (psel != dst.default_sel) {
            bool dup = false;
            for (uint8_t i = 0; i < dst.alt_count; ++i) {
                if (dst.alt_sel[i] == psel) {
                    dup = true;
                    break;
                }
            }
            if (!dup && dst.alt_count < kMaxHwAlts) {
                dst.alt_dxgi[dst.alt_count] = static_cast<uint16_t>(e.dxgi);
                dst.alt_sel[dst.alt_count] = psel;
                ++dst.alt_count;
            }
        }
    }
    return lut;
}
constexpr auto kHwToDxgi = build_hw_lut();

constexpr std::array<uint8_t, 78> build_buf_fmt_bytes() noexcept {
    std::array<uint8_t, 78> t{};
    for (uint32_t f = 1u; f <= 6u; ++f) t[f] = 1u;
    for (uint32_t f = 7u; f <= 19u; ++f) t[f] = 2u;
    for (uint32_t f = 20u; f <= 61u; ++f) t[f] = 4u;
    for (uint32_t f = 62u; f <= 71u; ++f) t[f] = 8u;
    for (uint32_t f = 72u; f <= 74u; ++f) t[f] = 12u;
    for (uint32_t f = 75u; f <= 77u; ++f) t[f] = 16u;
    return t;
}
constexpr auto kBufFmtBytes = build_buf_fmt_bytes();

constexpr bool verify_format_luts() noexcept {
    for (const FormatEntry& e : kFormats) {
        if (e.dxgi >= kDxgiLutSize || e.hw >= kHwLutSize) {
            return false;
        }
        if (kDxgiToHw[e.dxgi].valid == 0u) {
            return false;
        }
        uint32_t first_dxgi = 0;
        for (const FormatEntry& f : kFormats) {
            if (f.dxgi == e.dxgi) {
                first_dxgi = f.hw;
                break;
            }
        }
        if (kDxgiToHw[e.dxgi].hw != first_dxgi) {
            return false;
        }
        uint32_t expected = 0;
        for (const FormatEntry& f : kFormats) {
            if (f.hw == e.hw && f.sel == e.sel) {
                expected = f.dxgi;
                break;
            }
        }
        const HwLutEntry& h = kHwToDxgi[e.hw];
        const uint16_t psel = static_cast<uint16_t>(sel_field(e.sel));
        uint32_t got = 0;
        if (h.default_sel == psel) {
            got = h.default_dxgi;
        } else {
            for (uint8_t i = 0; i < h.alt_count; ++i) {
                if (h.alt_sel[i] == psel) {
                    got = h.alt_dxgi[i];
                    break;
                }
            }
        }
        if (got != expected) {
            return false;
        }
    }
    return true;
}
static_assert(verify_format_luts(), "GFX10 format LUT invariant failed");

int32_t to_fixed(float v, float lo, float hi, float scale, float nan_default) noexcept {
    if (std::isnan(v)) {
        v = nan_default;
    }
    v = std::clamp(v, lo, hi);
    return static_cast<int32_t>(std::lround(v * scale));
}

}  // namespace

// ---- V# ----

void encode(const BufferResource& d, uint32_t out[kBufferDwords]) noexcept {
    out[0] = static_cast<uint32_t>(d.base);
    out[1] = field(static_cast<uint32_t>(d.base >> 32), 0, 16) | field(d.stride, 16, 14) |
             field(d.cache_swizzle ? 1u : 0u, 30, 1) | field(d.swizzle_enable ? 1u : 0u, 31, 1);
    out[2] = d.num_records;
    out[3] = sel_field(d.dst_sel) | field(d.format, 12, 7) | field(d.index_stride, 21, 2) |
             field(d.add_tid_enable ? 1u : 0u, 23, 1) | field(d.resource_level ? 1u : 0u, 24, 1) |
             field(d.llc_noalloc, 26, 2) | field(d.oob_select, 28, 2) | field(d.type, 30, 2);
}

BufferResource decode_buffer(const uint32_t in[kBufferDwords]) noexcept {
    BufferResource d;
    d.base = uint64_t{in[0]} | (uint64_t{bits(in[1], 0, 16)} << 32);
    d.stride = bits(in[1], 16, 14);
    d.cache_swizzle = bits(in[1], 30, 1) != 0;
    d.swizzle_enable = bits(in[1], 31, 1) != 0;
    d.num_records = in[2];
    d.dst_sel = sel_from(in[3]);
    d.format = bits(in[3], 12, 7);
    d.index_stride = bits(in[3], 21, 2);
    d.add_tid_enable = bits(in[3], 23, 1) != 0;
    d.resource_level = bits(in[3], 24, 1) != 0;
    d.llc_noalloc = bits(in[3], 26, 2);
    d.oob_select = bits(in[3], 28, 2);
    d.type = bits(in[3], 30, 2);
    return d;
}

bool plausible_buffer(const uint32_t w[kBufferDwords]) noexcept {
    // Type 0, valid selects and format, unused bits 19..20 and 25 zero.
    // Bits 26..27 are LLC_NOALLOC on GFX10.3 / Xbox Series and may be non-zero.
    // resource_level is not checked: open-source drivers set it on gfx10, while the console's own
    // constant-buffer words leave it 0 (scalar loads ignore format, selects and that bit).
    const uint32_t w3 = w[3];
    return (w3 & 0xC2180000u) == 0u && valid_buffer_format((w3 >> 12) & 0x7Fu) && valid_sels(w3);
}

// ---- T# ----

void encode(const ImageResource& d, uint32_t out[kImageDwords]) noexcept {
    const uint64_t base = d.base >> 8;
    const uint32_t w = d.width == 0 ? 0u : d.width - 1u;
    const uint32_t h = d.height == 0 ? 0u : d.height - 1u;
    const uint32_t depth = d.depth == 0 ? 0u : d.depth - 1u;
    const uint64_t meta = d.meta_data_address >> 8;
    out[0] = static_cast<uint32_t>(base);
    out[1] = field(static_cast<uint32_t>(base >> 32), 0, 8) | field(d.min_lod, 8, 12) | field(d.format, 20, 9) |
             field(w, 30, 2);
    out[2] = field(w >> 2, 0, 14) | field(h, 14, 16) | field(d.resource_level ? 1u : 0u, 31, 1);
    out[3] = sel_field(d.dst_sel) | field(d.base_level, 12, 4) | field(d.last_level, 16, 4) | field(d.sw_mode, 20, 5) |
             field(d.bc_swizzle, 25, 3) | field(d.type, 28, 4);
    out[4] = field(depth, 0, 16) | field(d.base_array, 16, 16);
    out[5] = field(d.array_pitch, 0, 4) | field(d.max_mip, 4, 4) | field(d.min_lod_warn, 8, 12) |
             field(d.perf_mod, 20, 3) | field(d.corner_samples ? 1u : 0u, 23, 1) |
             field(d.lod_hdw_cnt_en ? 1u : 0u, 25, 1) | field(d.prt_default ? 1u : 0u, 26, 1) |
             field(d.big_page ? 1u : 0u, 31, 1);
    out[6] = field(d.counter_bank_id, 0, 8) | field(d.llc_noalloc, 8, 2) | field(d.iterate_256 ? 1u : 0u, 10, 1) |
             field(d.max_uncompressed_block_size, 15, 2) | field(d.max_compressed_block_size, 17, 2) |
             field(d.meta_pipe_aligned ? 1u : 0u, 19, 1) | field(d.write_compress_enable ? 1u : 0u, 20, 1) |
             field(d.compression_en ? 1u : 0u, 21, 1) | field(d.alpha_is_on_msb ? 1u : 0u, 22, 1) |
             field(d.color_transform ? 1u : 0u, 23, 1) | field(static_cast<uint32_t>(meta), 24, 8);
    out[7] = static_cast<uint32_t>(meta >> 8);
}

ImageResource decode_image(const uint32_t in[kImageDwords]) noexcept {
    ImageResource d;
    d.base = (uint64_t{in[0]} | (uint64_t{bits(in[1], 0, 8)} << 32)) << 8;
    d.min_lod = bits(in[1], 8, 12);
    d.format = bits(in[1], 20, 9);
    d.width = (bits(in[1], 30, 2) | (bits(in[2], 0, 14) << 2)) + 1u;
    d.height = bits(in[2], 14, 16) + 1u;
    d.resource_level = bits(in[2], 31, 1) != 0;
    d.dst_sel = sel_from(in[3]);
    d.base_level = bits(in[3], 12, 4);
    d.last_level = bits(in[3], 16, 4);
    d.sw_mode = bits(in[3], 20, 5);
    d.bc_swizzle = bits(in[3], 25, 3);
    d.type = bits(in[3], 28, 4);
    d.depth = bits(in[4], 0, 16) + 1u;
    d.base_array = bits(in[4], 16, 16);
    d.array_pitch = bits(in[5], 0, 4);
    d.max_mip = bits(in[5], 4, 4);
    d.min_lod_warn = bits(in[5], 8, 12);
    d.perf_mod = bits(in[5], 20, 3);
    d.corner_samples = bits(in[5], 23, 1) != 0;
    d.lod_hdw_cnt_en = bits(in[5], 25, 1) != 0;
    d.prt_default = bits(in[5], 26, 1) != 0;
    d.big_page = bits(in[5], 31, 1) != 0;
    d.counter_bank_id = bits(in[6], 0, 8);
    d.llc_noalloc = bits(in[6], 8, 2);
    d.iterate_256 = bits(in[6], 10, 1) != 0;
    d.max_uncompressed_block_size = bits(in[6], 15, 2);
    d.max_compressed_block_size = bits(in[6], 17, 2);
    d.meta_pipe_aligned = bits(in[6], 19, 1) != 0;
    d.write_compress_enable = bits(in[6], 20, 1) != 0;
    d.compression_en = bits(in[6], 21, 1) != 0;
    d.alpha_is_on_msb = bits(in[6], 22, 1) != 0;
    d.color_transform = bits(in[6], 23, 1) != 0;
    d.meta_data_address = ((uint64_t{in[7]} << 8) | bits(in[6], 24, 8)) << 8;
    return d;
}

bool plausible_image(const uint32_t w[kImageDwords]) noexcept {
    const uint32_t w1 = w[1];
    const uint32_t w2 = w[2];
    const uint32_t w3 = w[3];
    // type >= Tex1D (8) iff bit 31 of w3 is 1; resource_level == 1 && bit 30 == 0 iff (w2 >> 30) == 2.
    return (w3 >> 31) != 0u && (w2 >> 30) == 2u && (w1 & 0x20000000u) == 0u &&
           ((w3 >> 12) & 0xFu) <= ((w3 >> 16) & 0xFu) &&
           valid_image_format((w1 >> 20) & 0x1FFu) && valid_sels(w3);
}

SlotContent classify_slot(const uint32_t w[8]) noexcept {
    if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0u) {
        return SlotContent::Zero;
    }
    if ((w[3] >> 31) != 0u) {
        return plausible_image(w) ? SlotContent::Image : SlotContent::Unknown;
    }
    return plausible_buffer(w) ? SlotContent::Buffer : SlotContent::Unknown;
}

// ---- S# ----

void encode(const SamplerState& d, uint32_t out[kSamplerDwords]) noexcept {
    out[0] = field(d.clamp_x, 0, 3) | field(d.clamp_y, 3, 3) | field(d.clamp_z, 6, 3) |
             field(d.max_aniso_ratio, 9, 3) | field(d.depth_compare_func, 12, 3) |
             field(d.force_unnormalized ? 1u : 0u, 15, 1) | field(d.aniso_threshold, 16, 3) |
             field(d.mc_coord_trunc ? 1u : 0u, 19, 1) | field(d.force_degamma ? 1u : 0u, 20, 1) |
             field(d.aniso_bias, 21, 6) | field(d.trunc_coord ? 1u : 0u, 27, 1) |
             field(d.disable_cube_wrap ? 1u : 0u, 28, 1) | field(d.filter_mode, 29, 2) |
             field(d.skip_degamma ? 1u : 0u, 31, 1);
    out[1] = field(d.min_lod, 0, 12) | field(d.max_lod, 12, 12) | field(d.perf_mip, 24, 4) | field(d.perf_z, 28, 4);
    out[2] = field(d.lod_bias, 0, 14) | field(d.lod_bias_sec, 14, 6) | field(d.xy_mag_filter, 20, 2) |
             field(d.xy_min_filter, 22, 2) | field(d.z_filter, 24, 2) | field(d.mip_filter, 26, 2) |
             field(d.mip_point_preclamp ? 1u : 0u, 28, 1) | field(d.aniso_override ? 1u : 0u, 29, 1) |
             field(d.blend_prt ? 1u : 0u, 30, 1) | field(d.deriv_adjust_en ? 1u : 0u, 31, 1);
    out[3] = field(d.border_color_ptr, 0, 12) | field(d.border_color_type, 30, 2);
}

SamplerState decode_sampler(const uint32_t in[kSamplerDwords]) noexcept {
    SamplerState d;
    d.clamp_x = bits(in[0], 0, 3);
    d.clamp_y = bits(in[0], 3, 3);
    d.clamp_z = bits(in[0], 6, 3);
    d.max_aniso_ratio = bits(in[0], 9, 3);
    d.depth_compare_func = bits(in[0], 12, 3);
    d.force_unnormalized = bits(in[0], 15, 1) != 0;
    d.aniso_threshold = bits(in[0], 16, 3);
    d.mc_coord_trunc = bits(in[0], 19, 1) != 0;
    d.force_degamma = bits(in[0], 20, 1) != 0;
    d.aniso_bias = bits(in[0], 21, 6);
    d.trunc_coord = bits(in[0], 27, 1) != 0;
    d.disable_cube_wrap = bits(in[0], 28, 1) != 0;
    d.filter_mode = bits(in[0], 29, 2);
    d.skip_degamma = bits(in[0], 31, 1) != 0;
    d.min_lod = bits(in[1], 0, 12);
    d.max_lod = bits(in[1], 12, 12);
    d.perf_mip = bits(in[1], 24, 4);
    d.perf_z = bits(in[1], 28, 4);
    d.lod_bias = bits(in[2], 0, 14);
    d.lod_bias_sec = bits(in[2], 14, 6);
    d.xy_mag_filter = bits(in[2], 20, 2);
    d.xy_min_filter = bits(in[2], 22, 2);
    d.z_filter = bits(in[2], 24, 2);
    d.mip_filter = bits(in[2], 26, 2);
    d.mip_point_preclamp = bits(in[2], 28, 1) != 0;
    d.aniso_override = bits(in[2], 29, 1) != 0;
    d.blend_prt = bits(in[2], 30, 1) != 0;
    d.deriv_adjust_en = bits(in[2], 31, 1) != 0;
    d.border_color_ptr = bits(in[3], 0, 12);
    d.border_color_type = bits(in[3], 30, 2);
    return d;
}

bool plausible_sampler(const uint32_t w[kSamplerDwords]) noexcept {
    // Unused dword 3 bits 12..29 must be zero; enumerations in range.
    return (w[3] & 0x3ffff000u) == 0 && bits(w[0], 9, 3) <= 4 && bits(w[0], 29, 2) <= 2 && bits(w[2], 24, 2) <= 2;
}

// ---- Formats ----

bool hardware_format(uint32_t dxgi, HardwareFormat* out) noexcept {
    if (dxgi >= kDxgiLutSize) {
        return false;
    }
    const DxgiLutEntry& e = kDxgiToHw[dxgi];
    if (e.valid == 0u) {
        return false;
    }
    if (out != nullptr) {
        out->format = e.hw;
        out->swizzle = e.sel;
    }
    return true;
}

uint32_t dxgi_format(uint32_t hw, const Swizzle& dst_sel, bool* exact) noexcept {
    if (hw >= kHwLutSize) {
        if (exact != nullptr) {
            *exact = false;
        }
        return 0u;
    }
    const HwLutEntry& e = kHwToDxgi[hw];
    if (e.default_dxgi == 0u) {
        if (exact != nullptr) {
            *exact = false;
        }
        return 0u;
    }
    if (((dst_sel[0] | dst_sel[1] | dst_sel[2] | dst_sel[3]) & ~7u) == 0u) {
        const uint16_t psel = static_cast<uint16_t>(sel_field(dst_sel));
        if (psel == e.default_sel) {
            if (exact != nullptr) {
                *exact = true;
            }
            return e.default_dxgi;
        }
        for (uint8_t i = 0; i < e.alt_count; ++i) {
            if (e.alt_sel[i] == psel) {
                if (exact != nullptr) {
                    *exact = true;
                }
                return e.alt_dxgi[i];
            }
        }
    }
    if (exact != nullptr) {
        *exact = false;
    }
    // Preserve BGR channel order when alpha has a custom swizzle (e.g. {Z, Y, X, Zero}) so BGRA
    // textures do not fall back to RGBA8 and swap red/blue.
    if ((hw == 56u || hw == 130u) && dst_sel[0] == Sel::Z && dst_sel[1] == Sel::Y && dst_sel[2] == Sel::X) {
        return hw == 130u ? 91u : 87u;  // B8G8R8A8_UNORM_SRGB / B8G8R8A8_UNORM
    }
    // Preserve alpha-only intent for 8_UNORM masks like {1, 1, 1, X} where X feeds only alpha.
    if (hw == 1u && dst_sel[3] == Sel::X && dst_sel[0] != Sel::X && dst_sel[1] != Sel::X && dst_sel[2] != Sel::X) {
        return 65u;  // A8_UNORM
    }
    return e.default_dxgi;
}

uint32_t buffer_format_bytes(uint32_t f) noexcept {
    return f < kBufFmtBytes.size() ? kBufFmtBytes[f] : 0u;
}

Swizzle compose_component_mapping(const Swizzle& format_swizzle, uint32_t mapping) noexcept {
    Swizzle out{};
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t src = (mapping >> (3 * c)) & 7u;
        if (src <= 3) {
            out[c] = format_swizzle[src];
        } else if (src == 4) {
            out[c] = Sel::Zero;
        } else {
            out[c] = Sel::One;
        }
    }
    return out;
}

bool component_mapping_from(const Swizzle& format_swizzle, const Swizzle& dst_sel, uint32_t* mapping) noexcept {
    if (format_swizzle == dst_sel) {
        if (mapping != nullptr) {
            *mapping = 0x1688u;  // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING (R, G, B, A)
        }
        return true;
    }
    uint32_t m = 1u << 12;  // D3D12_SHADER_COMPONENT_MAPPING_ALWAYS_SET_BIT_AVOIDING_ZEROMEM_MISTAKES
    for (uint32_t c = 0; c < 4; ++c) {
        uint32_t src = 0xffu;
        if (dst_sel[c] == Sel::Zero) {
            src = 4;
        } else if (dst_sel[c] == Sel::One) {
            src = 5;
        } else {
            for (uint32_t k = 0; k < 4; ++k) {
                if (format_swizzle[k] == dst_sel[c]) {
                    src = k;
                    break;
                }
            }
            // GFX10 hardware supplies implicit defaults (Y=0, Z=0, W=1) for missing channels of
            // 1/2/3-component formats when referenced in their own canonical output slot (e.g.
            // R8/BC4 {X,X,X,W}, BC5 {Y,X,Z,W}, R11G11B10/BC6H {Z,Y,X,W}).
            if (src == 0xffu) {
                if (c == 1 && dst_sel[1] == Sel::Y && format_swizzle[1] == Sel::Zero) {
                    src = 1;
                } else if (c == 2 && dst_sel[2] == Sel::Z && format_swizzle[2] == Sel::Zero) {
                    src = 2;
                } else if (c == 3 && dst_sel[3] == Sel::W && format_swizzle[3] == Sel::One) {
                    src = 3;
                }
            }
        }
        if (src == 0xffu) {
            return false;
        }
        m |= src << (3 * c);
    }
    if (mapping != nullptr) {
        *mapping = m;
    }
    return true;
}

// ---- Samplers ----

uint32_t lod_to_u4_8(float lod) noexcept {
    return static_cast<uint32_t>(to_fixed(lod, 0.0f, 4095.0f / 256.0f, 256.0f, 0.0f));
}

float u4_8_to_lod(uint32_t v) noexcept {
    return static_cast<float>(v & 0xfffu) / 256.0f;
}

uint32_t bias_to_s6_8(float bias) noexcept {
    return static_cast<uint32_t>(to_fixed(bias, -32.0f, 8191.0f / 256.0f, 256.0f, 0.0f)) & 0x3fffu;
}

float s6_8_to_bias(uint32_t v) noexcept {
    int32_t s = static_cast<int32_t>(v & 0x3fffu);
    if ((s & 0x2000) != 0) {
        s -= 0x4000;
    }
    return static_cast<float>(s) / 256.0f;
}

namespace {

// D3D12_TEXTURE_ADDRESS_MODE (1 wrap, 2 mirror, 3 clamp, 4 border, 5 mirror once) <-> SQ_TEX_CLAMP.
constexpr uint32_t clamp_from_d3d12(uint32_t mode) noexcept {
    constexpr uint8_t kTable[6] = {0u, 0u, 1u, 2u, 6u, 3u};
    return mode < 6u ? kTable[mode] : 0u;
}

constexpr uint32_t d3d12_from_clamp(uint32_t clamp) noexcept {
    constexpr uint8_t kTable[8] = {1u, 2u, 3u, 5u, 4u, 5u, 4u, 5u};
    return clamp < 8u ? kTable[clamp] : 1u;
}

uint32_t aniso_ratio(uint32_t max_anisotropy) noexcept {
    if (max_anisotropy >= 16) return 4;
    if (max_anisotropy >= 8) return 3;
    if (max_anisotropy >= 4) return 2;
    if (max_anisotropy >= 2) return 1;
    return 0;
}

}  // namespace

SamplerState sampler_from_d3d12(const d3d12_state::SamplerDesc& d, bool* exact) noexcept {
    SamplerState s;
    bool ok = true;
    // D3D12_FILTER: bits 0..1 mip, 2..3 mag, 4..5 min (0 point, 1 linear), bit 6 anisotropic,
    // bits 7..8 reduction (0 standard, 1 comparison, 2 minimum, 3 maximum).
    const uint32_t f = d.filter;
    const bool aniso = (f & 0x40u) != 0;
    const uint32_t reduction = (f >> 7) & 3u;
    const uint32_t mip = f & 3u;
    const uint32_t mag = (f >> 2) & 3u;
    const uint32_t min = (f >> 4) & 3u;
    s.xy_mag_filter = aniso ? (mag != 0 ? 3u : 2u) : (mag != 0 ? 1u : 0u);
    s.xy_min_filter = aniso ? (min != 0 ? 3u : 2u) : (min != 0 ? 1u : 0u);
    s.mip_filter = mip != 0 ? 2u : 1u;
    s.z_filter = mag != 0 ? 2u : 1u;
    s.max_aniso_ratio = aniso ? aniso_ratio(d.max_anisotropy) : 0u;
    s.filter_mode = reduction == 2 ? 1u : (reduction == 3 ? 2u : 0u);
    s.depth_compare_func = reduction == 1 && d.comparison_func >= 1 && d.comparison_func <= 8 ? d.comparison_func - 1u : 0u;
    s.clamp_x = clamp_from_d3d12(d.address_u);
    s.clamp_y = clamp_from_d3d12(d.address_v);
    s.clamp_z = clamp_from_d3d12(d.address_w);
    s.min_lod = lod_to_u4_8(d.min_lod);
    s.max_lod = lod_to_u4_8(d.max_lod);
    s.lod_bias = bias_to_s6_8(d.mip_lod_bias);
    const float* c = d.border_color;
    if (c[0] == 0.0f && c[1] == 0.0f && c[2] == 0.0f) {
        s.border_color_type = c[3] == 0.0f ? 0u : 1u;
        ok = ok && (c[3] == 0.0f || c[3] == 1.0f);
    } else if (c[0] == 1.0f && c[1] == 1.0f && c[2] == 1.0f && c[3] == 1.0f) {
        s.border_color_type = 2;
    } else {
        s.border_color_type = 0;
        ok = false;
    }
    if (exact != nullptr) {
        *exact = ok;
    }
    return s;
}

DegammaOverride sampler_degamma_override(const SamplerState& s) noexcept {
    if (s.skip_degamma) {
        return DegammaOverride::SkipDegamma;
    }
    if (s.force_degamma) {
        return DegammaOverride::ForceDegamma;
    }
    return DegammaOverride::None;
}

namespace {

constexpr bool is_exact_clamp(uint32_t clamp) noexcept {
    // Exact SQ_TEX_CLAMP values: 0 (WRAP), 1 (MIRROR), 2 (CLAMP_LAST_TEXEL),
    // 3 (MIRROR_ONCE_HALF_BORDER), 6 (CLAMP_BORDER), 7 (MIRROR_ONCE_LAST_TEXEL).
    // Bitmask: (1<<0)|(1<<1)|(1<<2)|(1<<3)|(1<<6)|(1<<7) = 0xCF.
    return clamp <= 7u && ((0xCFu >> clamp) & 1u) != 0u;
}

d3d12_state::SamplerDesc convert_sampler_to_d3d12(const SamplerState& s, bool has_comparison_hint,
                                                  bool comparison_hint, bool* exact) noexcept {
    d3d12_state::SamplerDesc d;
    bool ok = !s.force_degamma && !s.skip_degamma && !s.force_unnormalized && s.border_color_type < 3u &&
              is_exact_clamp(s.clamp_x) && is_exact_clamp(s.clamp_y) && is_exact_clamp(s.clamp_z);
    const bool aniso = s.xy_mag_filter >= 2 || s.xy_min_filter >= 2;
    // SQ_TEX_XY_FILTER bit 0 encodes linear (1=BILINEAR, 3=ANISO_BILINEAR) vs point
    // (0=POINT, 2=ANISO_POINT), preserving ANISO_POINT and asymmetric mag/min filters.
    uint32_t f = (s.mip_filter == 2 ? 1u : 0u) | ((s.xy_mag_filter & 1u) << 2) | ((s.xy_min_filter & 1u) << 4) |
                 (aniso ? 0x40u : 0u);
    const bool use_comparison =
        s.filter_mode == 0 && (has_comparison_hint ? comparison_hint : (s.depth_compare_func != 0));
    if (s.filter_mode == 1) {
        f |= 2u << 7;
    } else if (s.filter_mode == 2) {
        f |= 3u << 7;
    } else if (use_comparison) {
        f |= 1u << 7;
    }
    d.filter = f;
    d.comparison_func = use_comparison ? (s.depth_compare_func & 7u) + 1u : 0u;
    d.address_u = d3d12_from_clamp(s.clamp_x);
    d.address_v = d3d12_from_clamp(s.clamp_y);
    d.address_w = d3d12_from_clamp(s.clamp_z);
    d.max_anisotropy = aniso ? (1u << std::min<uint32_t>(s.max_aniso_ratio, 4u)) : 1u;
    if (s.mip_filter == 0) {
        // SQ_TEX_MIP_FILTER_NONE disables mip selection on hardware (always samples base_level).
        d.min_lod = 0.0f;
        d.max_lod = 0.0f;
    } else {
        d.min_lod = u4_8_to_lod(s.min_lod);
        d.max_lod = u4_8_to_lod(s.max_lod);
    }
    d.mip_lod_bias = s6_8_to_bias(s.lod_bias);
    static constexpr float kBorderColors[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 1}, {1, 1, 1, 1}};
    const uint32_t t = s.border_color_type < 3u ? s.border_color_type : 0u;
    for (int i = 0; i < 4; ++i) {
        d.border_color[i] = kBorderColors[t][i];
    }
    if (exact != nullptr) {
        *exact = ok;
    }
    return d;
}

}  // namespace

d3d12_state::SamplerDesc d3d12_from_sampler(const SamplerState& s, bool* exact) noexcept {
    return convert_sampler_to_d3d12(s, false, false, exact);
}

d3d12_state::SamplerDesc d3d12_from_sampler_for_comparison(const SamplerState& s, bool comparison,
                                                           bool* exact) noexcept {
    return convert_sampler_to_d3d12(s, true, comparison, exact);
}

uint32_t image_effective_depth(const ImageResource& d) noexcept {
    switch (d.type) {
    case ImageType::Tex1D:
    case ImageType::Tex2D:
    case ImageType::Tex2DMsaa:
        return 1u;
    case ImageType::Tex3D:
        return d.depth == 0u ? 1u : (((d.depth - 1u) & 0x1fffu) + 1u);
    case ImageType::Cube: {
        const uint32_t base = d.base_array & 0x1fffu;
        const uint32_t last = d.depth == 0u ? (base + 5u) : ((d.depth - 1u) & 0x1fffu);
        return std::max(last + 1u, base + 6u);
    }
    case ImageType::Tex1DArray:
    case ImageType::Tex2DArray:
    case ImageType::Tex2DMsaaArray: {
        const uint32_t base = d.base_array & 0x1fffu;
        const uint32_t last = d.depth == 0u ? base : ((d.depth - 1u) & 0x1fffu);
        return std::max(last, base) + 1u;
    }
    default:
        return d.depth == 0u ? 1u : d.depth;
    }
}

uint32_t image_array_layers(const ImageResource& d) noexcept {
    switch (d.type) {
    case ImageType::Tex1D:
    case ImageType::Tex2D:
    case ImageType::Tex2DMsaa:
    case ImageType::Tex3D:
        return 1u;
    case ImageType::Cube: {
        const uint32_t base = d.base_array & 0x1fffu;
        const uint32_t last = d.depth == 0u ? (base + 5u) : ((d.depth - 1u) & 0x1fffu);
        const uint32_t raw_layers = last >= base ? (last - base + 1u) : 6u;
        const uint32_t cubes = std::max(1u, raw_layers / 6u);
        return cubes * 6u;
    }
    case ImageType::Tex1DArray:
    case ImageType::Tex2DArray:
    case ImageType::Tex2DMsaaArray: {
        const uint32_t base = d.base_array & 0x1fffu;
        const uint32_t last = d.depth == 0u ? base : ((d.depth - 1u) & 0x1fffu);
        return last >= base ? (last - base + 1u) : 1u;
    }
    default:
        return 1u;
    }
}

bool image_is_cube_array(const ImageResource& d) noexcept {
    if (d.type != ImageType::Cube) {
        return false;
    }
    return (d.base_array & 0x1fffu) != 0u || image_array_layers(d) > 6u;
}

uint32_t image_mip_count(const ImageResource& d) noexcept {
    if (d.type == ImageType::Tex2DMsaa || d.type == ImageType::Tex2DMsaaArray) {
        return 1u;
    }
    return d.last_level >= d.base_level ? (d.last_level - d.base_level + 1u) : 1u;
}

uint32_t image_sample_count(const ImageResource& d) noexcept {
    if (d.type == ImageType::Tex2DMsaa || d.type == ImageType::Tex2DMsaaArray) {
        return 1u << std::min<uint32_t>(d.last_level, 4u);
    }
    return 1u;
}

uint32_t image_linear_pitch_texels(const ImageResource& d) noexcept {
    if (d.sw_mode == 0 && (d.type == ImageType::Tex1D || d.type == ImageType::Tex2D) && d.depth > 1u) {
        // GFX10.3 SQ_IMG_RSRC_WORD4[13:0] encodes (pitch - 1) for linear 1D/2D images.
        return ((d.depth - 1u) & 0x3fffu) + 1u;
    }
    return d.width == 0 ? 1u : d.width;
}

uint64_t buffer_byte_size(const BufferResource& b) noexcept {
    if (b.stride != 0u && b.oob_select != Oob::Complete) {
        return uint64_t{b.num_records} * uint64_t{b.stride};
    }
    return uint64_t{b.num_records};
}

}  // namespace playgta6::gpu::gfx10
