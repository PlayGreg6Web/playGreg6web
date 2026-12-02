#include "gpu/gfx10_detile.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>

namespace playgta6::gpu::gfx10 {

namespace {

enum class SwizzleFamily : uint8_t {
    Linear = 0,
    Standard,  // _S (D3D12 Standard Swizzle)
    Display,   // _D (Displayable / X-first Morton)
    Rotated,   // _R (Rotated / Y-first Morton)
};

struct SwizzleTraits {
    SwizzleFamily family = SwizzleFamily::Linear;
    uint32_t blk_size_log2 = 0;  // 0 for Linear, 8 for 256B, 12 for 4KB, 16 for 64KB/Var
    bool xor_mode = false;
    bool valid = false;
};

constexpr std::array<SwizzleTraits, 32> build_swizzle_traits_table() noexcept {
    std::array<SwizzleTraits, 32> t{};
    t[0]  = {SwizzleFamily::Linear, 0, false, true};
    t[1]  = {SwizzleFamily::Standard, 8, false, true};
    t[2]  = {SwizzleFamily::Display, 8, false, true};
    t[3]  = {SwizzleFamily::Rotated, 8, false, true};
    t[5]  = {SwizzleFamily::Standard, 12, false, true};
    t[6]  = {SwizzleFamily::Display, 12, false, true};
    t[7]  = {SwizzleFamily::Rotated, 12, false, true};
    t[9]  = {SwizzleFamily::Standard, 16, false, true};
    t[10] = {SwizzleFamily::Display, 16, false, true};
    t[11] = {SwizzleFamily::Rotated, 16, false, true};
    t[13] = {SwizzleFamily::Standard, 16, false, true};
    t[14] = {SwizzleFamily::Display, 16, false, true};
    t[15] = {SwizzleFamily::Rotated, 16, false, true};
    t[25] = {SwizzleFamily::Standard, 16, true, true};
    t[26] = {SwizzleFamily::Display, 16, true, true};
    t[27] = {SwizzleFamily::Rotated, 16, true, true};
    t[29] = {SwizzleFamily::Standard, 16, true, true};
    t[30] = {SwizzleFamily::Display, 16, true, true};
    t[31] = {SwizzleFamily::Rotated, 16, true, true};
    return t;
}
constexpr auto kSwizzleTraitsTable = build_swizzle_traits_table();

constexpr std::array<SwizzleMode, 32> build_xbox_swizzle_table() noexcept {
    std::array<SwizzleMode, 32> t{};
    for (uint32_t i = 0; i < 32u; ++i) {
        t[i] = kSwizzleTraitsTable[i].valid ? static_cast<SwizzleMode>(i) : SwizzleMode::Unsupported;
    }
    return t;
}
constexpr auto kXboxSwizzleTable = build_xbox_swizzle_table();

constexpr SwizzleTraits classify_mode(SwizzleMode mode) noexcept {
    const uint32_t idx = static_cast<uint32_t>(mode);
    return idx < kSwizzleTraitsTable.size() ? kSwizzleTraitsTable[idx]
                                            : SwizzleTraits{SwizzleFamily::Linear, 0, false, false};
}

// Convert bytes_per_block in {1, 2, 4, 8, 16} to log2 in [0..4], or 0xFF if invalid.
constexpr uint32_t bpp_to_log2(uint32_t bytes_per_block) noexcept {
    switch (bytes_per_block) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        default: return 0xFFu;
    }
}

constexpr std::array<FormatGeometry, 192> build_format_geometry_table() noexcept {
    std::array<FormatGeometry, 192> t{};
    auto set = [&](std::initializer_list<uint32_t> fmts, FormatGeometry g) {
        for (uint32_t f : fmts) {
            t[f] = g;
        }
    };
    // 16 bytes per pixel (128-bit)
    set({1, 2, 3, 4}, {1, 1, 16, false, true});
    // 8 bytes per pixel (64-bit)
    set({9, 10, 11, 12, 13, 14, 15, 16, 17, 18}, {1, 1, 8, false, true});
    // 4 bytes per pixel (32-bit, including XR_BIAS 89 and Xbox 116/117/189)
    set({23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
         39, 40, 41, 42, 43, 67, 87, 88, 89, 90, 91, 92, 93, 116, 117, 189},
        {1, 1, 4, false, true});
    // 2 bytes per pixel (16-bit)
    set({48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 85, 86, 115}, {1, 1, 2, false, true});
    // 1 byte per pixel (8-bit, including Xbox R4G4_UNORM 190)
    set({60, 61, 62, 63, 64, 65, 190}, {1, 1, 1, false, true});
    // Block-compressed 4x4, 8 bytes per block (BC1, BC4)
    set({70, 71, 72, 79, 80, 81}, {4, 4, 8, true, true});
    // Block-compressed 4x4, 16 bytes per block (BC2, BC3, BC5, BC6H, BC7)
    set({73, 74, 75, 76, 77, 78, 82, 83, 84, 94, 95, 96, 97, 98, 99}, {4, 4, 16, true, true});
    return t;
}
constexpr auto kFormatGeometryTable = build_format_geometry_table();

// Portable software PDEP: deposits contiguous low bits of `value` into the bit positions set in `mask`.
constexpr uint32_t deposit_bits(uint32_t value, uint32_t mask) noexcept {
    uint32_t result = 0;
    uint32_t src_bit = 0;
    while (mask != 0) {
        const uint32_t lsb = mask & (~mask + 1u);
        if ((value >> src_bit) & 1u) {
            result |= lsb;
        }
        mask &= mask - 1u;
        ++src_bit;
    }
    return result;
}

// Per-address-bit swizzle equations of the non-XOR GFX10 modes, taken from AMD addrlib's public
// pattern tables (src/core/imported/addrlib/src/gfx10/gfx10SwizzlePattern.h, RB+ variants, which
// RDNA2 uses): GFX10_SW_{256,4K,64K}_{S,D}_RBPLUS_PATINFO and GFX10_SW_{4K,64K}_S3_RBPLUS_PATINFO,
// indexed by log2(bytes per element). Entry i is the source of address bit i: 0 = byte within the
// element (always 0 for an element's first byte), else axis | coordinate bit, with x/y/z counted in
// elements (texels or 4x4 blocks). In each family the 256B/4KB equation is the low 8/12 entries
// of the 64KB one, so one 16-entry table per family covers all three block sizes.
using BitEq = uint8_t;
constexpr BitEq kX = 0x10u;
constexpr BitEq kY = 0x20u;
constexpr BitEq kZ = 0x30u;
constexpr BitEq X(uint32_t b) { return static_cast<BitEq>(kX | b); }
constexpr BitEq Y(uint32_t b) { return static_cast<BitEq>(kY | b); }
constexpr BitEq Z(uint32_t b) { return static_cast<BitEq>(kZ | b); }

// SW_256B_S / SW_4KB_S / SW_64KB_S (2D; thin).
constexpr BitEq kEqStandard[5][16] = {
    {X(0), X(1), X(2), X(3), Y(0), Y(1), Y(2), Y(3), Y(4), X(4), Y(5), X(5), Y(6), X(6), Y(7), X(7)},
    {0, X(0), X(1), X(2), Y(0), Y(1), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6), Y(6), X(7)},
    {0, 0, X(0), X(1), Y(0), Y(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5), Y(6), X(6)},
    {0, 0, 0, X(0), Y(0), Y(1), X(1), X(2), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6)},
    {0, 0, 0, 0, Y(0), Y(1), X(0), X(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5)},
};

// SW_256B_D / SW_4KB_D / SW_64KB_D (2D; also used per slice for 3D surfaces).
constexpr BitEq kEqDisplay[5][16] = {
    {X(0), X(1), X(2), Y(1), Y(0), Y(2), X(3), Y(3), Y(4), X(4), Y(5), X(5), Y(6), X(6), Y(7), X(7)},
    {0, X(0), X(1), X(2), Y(0), Y(1), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6), Y(6), X(7)},
    {0, 0, X(0), X(1), Y(0), Y(1), X(2), Y(2), Y(3), X(3), Y(4), X(4), Y(5), X(5), Y(6), X(6)},
    {0, 0, 0, X(0), Y(0), X(1), X(2), Y(1), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6)},
    {0, 0, 0, 0, X(0), Y(0), X(1), Y(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5)},
};

// SW_4KB_S / SW_64KB_S on 3D surfaces (thick, "S3").
constexpr BitEq kEqStandard3D[5][16] = {
    {X(0), X(1), Z(0), Y(0), Z(1), Y(1), X(2), Z(2), Y(2), X(3), Z(3), Y(3), X(4), Z(4), Y(4), X(5)},
    {0, X(0), Z(0), Y(0), Z(1), Y(1), X(1), Z(2), Y(2), X(2), Z(3), Y(3), X(3), Z(4), Y(4), X(4)},
    {0, 0, X(0), Y(0), Z(0), Y(1), X(1), Z(1), Y(2), X(2), Z(2), Y(3), X(3), Z(3), Y(4), X(4)},
    {0, 0, 0, X(0), Z(0), Y(0), X(1), Z(1), Y(1), X(2), Z(2), Y(2), X(3), Z(3), Y(3), X(4)},
    {0, 0, 0, 0, Z(0), Y(0), X(0), Z(1), Y(1), X(1), Z(2), Y(2), X(2), Z(3), Y(3), X(3)},
};

// 16-bit intra-tile coordinate interleave masks (x is in bytes, y is in blocks), used for the _R
// modes only. GFX10 addrlib defines no pattern for 256B_R / 4KB_R / 64KB_R / VAR_R; these masks
// are not taken from it.
struct Masks2D {
    uint16_t x_bytes_mask;
    uint16_t y_mask;
};

// Y-first Morton masks for the _R modes, indexed by bpp_log2 (0..4).
constexpr Masks2D kMasks2DRotated[5] = {
    {0xAAA3u, 0x555Cu},  // 1B  (8bpp):   256B=16x16, 4KB=64x64,  64KB=256x256
    {0xAAD3u, 0x552Cu},  // 2B  (16bpp):  256B=16x8,  4KB=64x32,  64KB=256x128
    {0xAAABu, 0x5554u},  // 4B  (32bpp):  256B=8x8,   4KB=32x32,  64KB=128x128
    {0xAAD7u, 0x5528u},  // 8B  (64bpp):  256B=8x4,   4KB=32x16,  64KB=128x64
    {0xAAAFu, 0x5550u},  // 16B (128bpp): 256B=4x4,   4KB=16x16,  64KB=64x64
};

// Compile-time verification: in every equation the low bpp_log2 entries are the byte within the
// element, and each axis uses coordinate bits 0..n-1 exactly once within 256B, 4KB and 64KB.
constexpr bool verify_equation(const BitEq* eq, uint32_t b, bool thick) noexcept {
    for (uint32_t i = 0; i < b; ++i) {
        if (eq[i] != 0) return false;
    }
    for (uint32_t blk : {8u, 12u, 16u}) {
        uint32_t seen[4] = {0, 0, 0, 0};
        for (uint32_t i = b; i < blk; ++i) {
            const uint32_t axis = eq[i] >> 4;
            const uint32_t bit = eq[i] & 0xFu;
            if (axis == 0 || axis > 3 || (axis == 3 && !thick)) return false;
            if (seen[axis] & (1u << bit)) return false;
            seen[axis] |= 1u << bit;
        }
        for (uint32_t axis = 1; axis <= 3; ++axis) {
            if ((seen[axis] & (seen[axis] + 1u)) != 0) return false;  // bits 0..n-1, no gaps
        }
    }
    return true;
}

constexpr bool verify_mask_tables() noexcept {
    constexpr uint32_t kExpectedW256[5] = {4, 4, 3, 3, 2};
    constexpr uint32_t kExpectedH256[5] = {4, 3, 3, 2, 2};
    for (uint32_t b = 0; b < 5; ++b) {
        if (!verify_equation(kEqStandard[b], b, false) || !verify_equation(kEqDisplay[b], b, false) ||
            !verify_equation(kEqStandard3D[b], b, true)) {
            return false;
        }
        const uint16_t bpp_bits = static_cast<uint16_t>((1u << b) - 1u);
        const Masks2D sets[1] = {kMasks2DRotated[b]};
        for (const auto& m : sets) {
            if ((m.x_bytes_mask & m.y_mask) != 0u) return false;
            if ((m.x_bytes_mask | m.y_mask) != 0xFFFFu) return false;
            if ((m.x_bytes_mask & bpp_bits) != bpp_bits) return false;
            const uint32_t x256 = static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(m.x_bytes_mask & 0xFFu)));
            const uint32_t y256 = static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(m.y_mask & 0xFFu)));
            if (x256 - b != kExpectedW256[b] || y256 != kExpectedH256[b]) return false;
            const uint32_t x4k = static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(m.x_bytes_mask & 0xFFFu)));
            const uint32_t y4k = static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(m.y_mask & 0xFFFu)));
            if (x4k - b != kExpectedW256[b] + 2u || y4k != kExpectedH256[b] + 2u) return false;
            const uint32_t x64k = static_cast<uint32_t>(std::popcount(m.x_bytes_mask));
            const uint32_t y64k = static_cast<uint32_t>(std::popcount(m.y_mask));
            if (x64k - b != kExpectedW256[b] + 4u || y64k != kExpectedH256[b] + 4u) return false;
        }
    }
    return true;
}
static_assert(verify_mask_tables(), "GFX10 swizzle mask table invariant failed");

// GFX10 64KB/Var _X pipe-bank XOR: leaves bits [0..7] (256B pipe interleave) untouched, XORs
// pipe/bank bits [8..11] with reverse-ordered upper intra-tile bits [15..12], and applies the
// optional 8-bit hardware pipe_bank_xor seed into bits [8..15]. Bijective on [0..65535] for every
// 8-bit pipe_bank_xor value (and identical to the zero-seed involution when pipe_bank_xor == 0).
constexpr uint32_t apply_gfx10_xor_64k(uint32_t intra, uint32_t pipe_bank_xor = 0u) noexcept {
    const uint32_t hi = (intra >> 12) & 0xFu;
    const uint32_t rev = ((hi & 1u) << 3) | ((hi & 2u) << 1) | ((hi & 4u) >> 1) | ((hi & 8u) >> 3);
    const uint32_t seed = (pipe_bank_xor & 0xFFu) << 8;
    return intra ^ (rev << 8) ^ seed;
}

struct TileShape {
    uint32_t w_log2 = 0;
    uint32_t h_log2 = 0;
    uint32_t d_log2 = 0;
    uint32_t blk_size_log2 = 0;
    uint32_t run_log2 = 0;  // contiguous low-X element run (below XOR bit 8)
    uint32_t b256w = 0;     // 256B sub-block log2 dimensions
    uint32_t b256h = 0;
    uint32_t b256d = 0;
    const BitEq* eq = nullptr;  // _S / _D / S3: addrlib equation (first blk_size_log2 entries)
    uint16_t x_mask = 0;        // _R only (eq == nullptr)
    uint16_t y_mask = 0;
    bool xor_mode = false;
    bool thick_3d = false;
};

constexpr TileShape compute_tile_shape_slow(SwizzleFamily family, uint32_t blk_size_log2, uint32_t bpp_log2,
                                            bool is_3d) noexcept {
    TileShape s{};
    s.blk_size_log2 = blk_size_log2;
    const uint16_t blk_mask = static_cast<uint16_t>((1u << blk_size_log2) - 1u);

    // addrlib (Gfx10Lib::GetSwizzlePatternInfo): 3D surfaces in 4KB_S / 64KB_S use the thick S3
    // patterns; 256B modes and _D / _R modes stack 2D tiled slices along Z.
    const bool thick = is_3d && family == SwizzleFamily::Standard && blk_size_log2 >= 12u;
    if (family == SwizzleFamily::Standard || family == SwizzleFamily::Display) {
        s.eq = thick ? kEqStandard3D[bpp_log2]
                     : (family == SwizzleFamily::Standard ? kEqStandard[bpp_log2] : kEqDisplay[bpp_log2]);
        uint32_t extent[4] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < blk_size_log2; ++i) {
            const uint32_t axis = s.eq[i] >> 4;
            if (axis != 0) {
                const uint32_t bit = (s.eq[i] & 0xFu) + 1u;
                extent[axis] = std::max(extent[axis], bit);
                if (i < 8u) {
                    if (axis == 1u) s.b256w = std::max(s.b256w, bit);
                    if (axis == 2u) s.b256h = std::max(s.b256h, bit);
                    if (axis == 3u) s.b256d = std::max(s.b256d, bit);
                }
            }
        }
        s.w_log2 = extent[1];
        s.h_log2 = extent[2];
        s.d_log2 = extent[3];
        s.thick_3d = thick;
    } else if (family == SwizzleFamily::Rotated) {
        constexpr uint32_t kW256[5] = {4, 4, 3, 3, 2};
        constexpr uint32_t kH256[5] = {4, 3, 3, 2, 2};
        const Masks2D m = kMasks2DRotated[bpp_log2];
        s.x_mask = static_cast<uint16_t>(m.x_bytes_mask & blk_mask);
        s.y_mask = static_cast<uint16_t>(m.y_mask & blk_mask);
        s.w_log2 = static_cast<uint32_t>(std::popcount(s.x_mask)) - bpp_log2;
        s.h_log2 = static_cast<uint32_t>(std::popcount(s.y_mask));
        s.d_log2 = 0;
        s.b256w = kW256[bpp_log2];
        s.b256h = kH256[bpp_log2];
        s.b256d = 0;
        s.thick_3d = false;
    }
    const uint32_t run_cap = std::min(blk_size_log2, 8u);
    for (uint32_t bit = bpp_log2; bit < run_cap; ++bit) {
        const bool x_bit = s.eq != nullptr ? s.eq[bit] == X(s.run_log2) : (s.x_mask & (1u << bit)) != 0u;
        if (!x_bit) break;
        ++s.run_log2;
    }
    return s;
}

struct TileShapeLut {
    TileShape entry[3][3][5][2]{};  // [family - 1][blk_idx (8/12/16)][bpp_log2][is_3d]
};

constexpr TileShapeLut build_tile_shape_lut() noexcept {
    TileShapeLut lut{};
    constexpr SwizzleFamily kFams[3] = {SwizzleFamily::Standard, SwizzleFamily::Display, SwizzleFamily::Rotated};
    constexpr uint32_t kBlks[3] = {8u, 12u, 16u};
    for (uint32_t f = 0; f < 3u; ++f) {
        for (uint32_t b = 0; b < 3u; ++b) {
            for (uint32_t p = 0; p < 5u; ++p) {
                for (uint32_t d = 0; d < 2u; ++d) {
                    lut.entry[f][b][p][d] = compute_tile_shape_slow(kFams[f], kBlks[b], p, d != 0u);
                }
            }
        }
    }
    return lut;
}
constexpr TileShapeLut kTileShapeLut = build_tile_shape_lut();

constexpr bool verify_tile_shape_lut() noexcept {
    for (uint32_t f = 0; f < 3u; ++f) {
        for (uint32_t b = 0; b < 3u; ++b) {
            for (uint32_t p = 0; p < 5u; ++p) {
                for (uint32_t d = 0; d < 2u; ++d) {
                    const TileShape& s = kTileShapeLut.entry[f][b][p][d];
                    const uint32_t tile_w = 1u << s.w_log2;
                    const uint32_t tile_h = 1u << s.h_log2;
                    const uint32_t run_bytes = 1u << (s.run_log2 + p);
                    if (tile_w > 256u || tile_h > 256u) return false;
                    if (s.run_log2 > s.w_log2 || (tile_w >> s.run_log2) > 256u) return false;
                    if (run_bytes != 4u && run_bytes != 8u && run_bytes != 16u && run_bytes != 32u) return false;
                }
            }
        }
    }
    return true;
}
static_assert(verify_tile_shape_lut(), "GFX10 tile shape LUT invariant failed");

constexpr TileShape compute_tile_shape(SwizzleTraits traits, uint32_t bpp_log2, bool is_3d) noexcept {
    const uint32_t fam_idx = static_cast<uint32_t>(traits.family) - 1u;
    const uint32_t blk_idx = (traits.blk_size_log2 - 8u) >> 2;
    TileShape s = kTileShapeLut.entry[fam_idx][blk_idx][bpp_log2][is_3d ? 1u : 0u];
    s.xor_mode = traits.xor_mode;
    return s;
}

constexpr uint32_t apply_equation(const BitEq* eq, uint32_t blk_size_log2, uint32_t x, uint32_t y,
                                  uint32_t z) noexcept {
    uint32_t intra = 0;
    for (uint32_t i = 0; i < blk_size_log2; ++i) {
        const uint32_t axis = eq[i] >> 4;
        const uint32_t bit = eq[i] & 0xFu;
        const uint32_t coord = axis == 1 ? x : (axis == 2 ? y : z);
        if (axis != 0) {
            intra |= ((coord >> bit) & 1u) << i;
        }
    }
    return intra;
}

constexpr size_t tiled_byte_offset_shape(const TileShape& shape, uint32_t bpp_log2, uint32_t bx, uint32_t by,
                                         uint32_t bz, uint32_t tiles_per_row, uint32_t tiles_per_col,
                                         uint32_t pipe_bank_xor = 0u) noexcept {
    const uint32_t tile_w_mask = (1u << shape.w_log2) - 1u;
    const uint32_t tile_h_mask = (1u << shape.h_log2) - 1u;
    const uint32_t tile_d_mask = (1u << shape.d_log2) - 1u;

    const uint32_t tile_x = bx >> shape.w_log2;
    const uint32_t tile_y = by >> shape.h_log2;
    const uint32_t tile_z = bz >> shape.d_log2;

    const uint32_t local_y = by & tile_h_mask;
    const uint32_t local_z = bz & tile_d_mask;

    uint32_t intra = 0;
    if (shape.eq != nullptr) {
        intra = apply_equation(shape.eq, shape.blk_size_log2, bx & tile_w_mask, local_y, local_z);
    } else {
        const uint32_t local_x_bytes = (bx & tile_w_mask) << bpp_log2;
        intra = deposit_bits(local_x_bytes, shape.x_mask) | deposit_bits(local_y, shape.y_mask);
    }
    if (shape.xor_mode) {
        intra = apply_gfx10_xor_64k(intra, pipe_bank_xor);
    }

    const size_t tiles_per_slice = static_cast<size_t>(tiles_per_row) * static_cast<size_t>(tiles_per_col);
    const size_t tile_index = static_cast<size_t>(tile_z) * tiles_per_slice +
                              static_cast<size_t>(tile_y) * static_cast<size_t>(tiles_per_row) +
                              static_cast<size_t>(tile_x);
    return (tile_index << shape.blk_size_log2) + static_cast<size_t>(intra);
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    *out = a + b;
    return true;
}

bool checked_align_pow2_u64(uint64_t v, uint64_t a, uint64_t* out) noexcept {
    if (a == 0u || (a & (a - 1u)) != 0u) {
        return false;
    }
    if (v > std::numeric_limits<uint64_t>::max() - (a - 1u)) {
        return false;
    }
    *out = (v + a - 1u) & ~(a - 1u);
    return true;
}

struct SubresourcePlan {
    bool ok = false;
    const char* error = nullptr;
    SwizzleMode mode = SwizzleMode::Unsupported;
    SwizzleTraits traits{};
    FormatGeometry fmt{};
    uint32_t bpp_log2 = 0;
    uint32_t pipe_bank_xor = 0;
    uint32_t blocks_x = 0;
    uint32_t blocks_y = 0;
    uint32_t slices = 0;
    uint32_t linear_row_pitch = 0;
    uint32_t src_row_pitch = 0;  // Linear mode only
    TileShape tile_shape{};      // Tiled modes only
    uint32_t tiles_x = 0;        // Tiled modes only
    uint32_t tiles_y = 0;        // Tiled modes only
    uint32_t tiles_z = 0;        // Tiled modes only
    size_t linear_total_bytes = 0;
    size_t tiled_total_bytes = 0;
};

SubresourcePlan plan_subresource(const TextureLayoutDesc& desc, uint32_t mip) noexcept {
    SubresourcePlan p{};

    p.fmt = format_geometry(desc.dxgi_format);
    if (!p.fmt.supported) {
        p.error = "unsupported DXGI format";
        return p;
    }
    p.bpp_log2 = bpp_to_log2(p.fmt.bytes_per_block);
    if (p.bpp_log2 == 0xFFu) {
        p.error = "unsupported format block byte size";
        return p;
    }

    p.mode = decode_d3d12_layout(desc.d3d12_layout);
    p.traits = classify_mode(p.mode);
    if (!p.traits.valid) {
        p.error = "unsupported D3D12 texture layout / swizzle mode";
        return p;
    }
    p.pipe_bank_xor = p.traits.xor_mode ? (desc.pipe_bank_xor & 0xFFu) : 0u;

    if (desc.width == 0 || desc.height == 0 || desc.depth == 0) {
        p.error = "invalid texture dimensions (width, height, and depth must be non-zero)";
        return p;
    }
    if (desc.depth > 1u && desc.array_size > 1u) {
        p.error = "3D textures have no array slices";
        return p;
    }

    const uint32_t effective_mips = desc.mip_levels == 0 ? 1u : desc.mip_levels;
    if (mip >= effective_mips) {
        p.error = "mip level out of range";
        return p;
    }

    const uint32_t mip_w = mip >= 32u ? 1u : std::max(1u, desc.width >> mip);
    const uint32_t mip_h = mip >= 32u ? 1u : std::max(1u, desc.height >> mip);
    const uint32_t mip_d = mip >= 32u ? 1u : std::max(1u, desc.depth >> mip);

    const uint64_t bx64 = (static_cast<uint64_t>(mip_w) + p.fmt.block_width - 1u) / p.fmt.block_width;
    const uint64_t by64 = (static_cast<uint64_t>(mip_h) + p.fmt.block_height - 1u) / p.fmt.block_height;
    if (bx64 == 0 || by64 == 0 || bx64 > std::numeric_limits<uint32_t>::max() ||
        by64 > std::numeric_limits<uint32_t>::max()) {
        p.error = "subresource block dimensions overflow";
        return p;
    }
    p.blocks_x = static_cast<uint32_t>(bx64);
    p.blocks_y = static_cast<uint32_t>(by64);
    p.slices = mip_d;

    uint64_t linear_row64 = 0;
    if (!checked_mul_u64(p.blocks_x, p.fmt.bytes_per_block, &linear_row64) ||
        linear_row64 > std::numeric_limits<uint32_t>::max()) {
        p.error = "linear row pitch overflow";
        return p;
    }
    p.linear_row_pitch = static_cast<uint32_t>(linear_row64);

    uint64_t linear_slice64 = 0;
    uint64_t linear_total64 = 0;
    if (!checked_mul_u64(linear_row64, p.blocks_y, &linear_slice64) ||
        !checked_mul_u64(linear_slice64, p.slices, &linear_total64) ||
        linear_total64 > std::numeric_limits<size_t>::max()) {
        p.error = "linear output size overflow";
        return p;
    }
    p.linear_total_bytes = static_cast<size_t>(linear_total64);

    if (p.traits.family == SwizzleFamily::Linear) {
        if (desc.pitch_bytes != 0 && desc.pitch_bytes < p.linear_row_pitch) {
            p.error = "linear pitch_bytes is smaller than tight row width";
            return p;
        }
        p.src_row_pitch = desc.pitch_bytes != 0 ? desc.pitch_bytes : p.linear_row_pitch;

        uint64_t src_slice64 = 0;
        uint64_t src_total64 = 0;
        if (!checked_mul_u64(p.src_row_pitch, p.blocks_y, &src_slice64) ||
            !checked_mul_u64(src_slice64, p.slices, &src_total64) ||
            src_total64 > std::numeric_limits<size_t>::max()) {
            p.error = "linear source footprint overflow";
            return p;
        }
        p.tiled_total_bytes = static_cast<size_t>(src_total64);
    } else {
        uint32_t pitch_in_blocks = p.blocks_x;
        if (desc.pitch_bytes != 0) {
            if (desc.pitch_bytes < p.linear_row_pitch) {
                p.error = "tiled pitch_bytes is smaller than tight row width";
                return p;
            }
            if ((desc.pitch_bytes % p.fmt.bytes_per_block) != 0u) {
                p.error = "tiled pitch_bytes is not a multiple of bytes_per_block";
                return p;
            }
            pitch_in_blocks = desc.pitch_bytes / p.fmt.bytes_per_block;
        }

        const bool is_3d = desc.depth > 1u;
        p.tile_shape = compute_tile_shape(p.traits, p.bpp_log2, is_3d);

        const uint64_t tile_w = uint64_t{1} << p.tile_shape.w_log2;
        const uint64_t tile_h = uint64_t{1} << p.tile_shape.h_log2;
        const uint64_t tile_d = uint64_t{1} << p.tile_shape.d_log2;
        const uint64_t tx64 = (static_cast<uint64_t>(pitch_in_blocks) + tile_w - 1u) >> p.tile_shape.w_log2;
        const uint64_t ty64 = (static_cast<uint64_t>(p.blocks_y) + tile_h - 1u) >> p.tile_shape.h_log2;
        const uint64_t tz64 = (static_cast<uint64_t>(p.slices) + tile_d - 1u) >> p.tile_shape.d_log2;
        if (tx64 == 0 || ty64 == 0 || tz64 == 0 || tx64 > std::numeric_limits<uint32_t>::max() ||
            ty64 > std::numeric_limits<uint32_t>::max() || tz64 > std::numeric_limits<uint32_t>::max()) {
            p.error = "tiled grid dimensions overflow";
            return p;
        }
        p.tiles_x = static_cast<uint32_t>(tx64);
        p.tiles_y = static_cast<uint32_t>(ty64);
        p.tiles_z = static_cast<uint32_t>(tz64);

        uint64_t tiles_xy64 = 0;
        uint64_t total_tiles64 = 0;
        uint64_t total_bytes64 = 0;
        const uint64_t tile_bytes = uint64_t{1} << p.tile_shape.blk_size_log2;
        if (!checked_mul_u64(tx64, ty64, &tiles_xy64) ||
            !checked_mul_u64(tiles_xy64, tz64, &total_tiles64) ||
            !checked_mul_u64(total_tiles64, tile_bytes, &total_bytes64) ||
            total_bytes64 > std::numeric_limits<size_t>::max()) {
            p.error = "tiled footprint byte size overflow";
            return p;
        }
        p.tiled_total_bytes = static_cast<size_t>(total_bytes64);
    }

    p.ok = true;
    return p;
}

// One element (or row/slice) copy; the element sizes of the supported formats get a fixed-size
// copy the compiler inlines instead of a memcpy call per element.
inline void copy_element(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    switch (n) {
        case 1: std::memcpy(dst, src, 1); break;
        case 2: std::memcpy(dst, src, 2); break;
        case 4: std::memcpy(dst, src, 4); break;
        case 8: std::memcpy(dst, src, 8); break;
        case 16: std::memcpy(dst, src, 16); break;
        case 32: std::memcpy(dst, src, 32); break;
        default: std::memcpy(dst, src, n); break;
    }
}

struct TiledCopyParams {
    TileShape shape{};
    uint32_t bpp_log2 = 0;
    uint32_t bpe = 0;
    uint32_t pipe_bank_xor = 0;
    uint32_t bx = 0;
    uint32_t by = 0;
    uint32_t z0 = 0;
    uint32_t nz = 0;
    uint32_t row_pitch = 0;
    uint32_t tail_x = 0;
    uint32_t tail_y = 0;
    bool in_tail = false;
    uint64_t slice_stride = 0;
    uint64_t macro_offset = 0;
    uint32_t tiles_per_row = 0;
};

// Proves upfront that every tile touched by `tp` lies completely within `surf_size`.
bool tiled_copy_in_bounds(const TiledCopyParams& tp, size_t surf_size) noexcept {
    if (tp.bx == 0u || tp.by == 0u || tp.nz == 0u) {
        return true;
    }
    const TileShape& s = tp.shape;
    const uint64_t tile_bytes = uint64_t{1} << s.blk_size_log2;
    const uint32_t max_z = tp.z0 + tp.nz - 1u;
    const uint64_t max_slice = s.thick_3d ? (max_z >> s.d_log2) : max_z;
    const uint64_t max_blk_index =
        tp.in_tail ? 0ull
                   : (uint64_t{(tp.by - 1u) >> s.h_log2} * tp.tiles_per_row + ((tp.bx - 1u) >> s.w_log2));
    uint64_t max_slice_off = 0, max_blk_off = 0, max_base = 0, max_end = 0;
    return checked_mul_u64(tp.slice_stride, max_slice, &max_slice_off) &&
           checked_mul_u64(max_blk_index, tile_bytes, &max_blk_off) &&
           checked_add_u64(max_slice_off, tp.macro_offset, &max_base) &&
           checked_add_u64(max_base, max_blk_off, &max_base) &&
           checked_add_u64(max_base, tile_bytes, &max_end) &&
           max_end <= surf_size;
}

template <bool kDetile, uint32_t kRunBytes>
void run_tiled_copy_fast(const TiledCopyParams& tp,
                         const uint32_t* x_intra_lut,
                         const uint32_t* x_run_lut,
                         const uint32_t* y_intra_lut,
                         std::conditional_t<kDetile, uint8_t*, const uint8_t*> lin_base,
                         std::conditional_t<kDetile, const uint8_t*, uint8_t*> surf_base) noexcept {
    const TileShape& s = tp.shape;
    const uint32_t tile_w = 1u << s.w_log2;
    const uint32_t tile_w_mask = tile_w - 1u;
    const uint32_t tile_h_mask = (1u << s.h_log2) - 1u;
    const uint32_t run_log2 = s.run_log2;
    const uint32_t run_elems = 1u << run_log2;
    const uint32_t run_mask = run_elems - 1u;
    const uint32_t runs_per_tile = tile_w >> run_log2;
    const uint32_t full_tiles = tp.bx >> s.w_log2;
    const uint32_t rem_x = tp.bx & tile_w_mask;
    const uint32_t full_rem_runs = rem_x >> run_log2;
    const uint32_t tail_elems = rem_x & run_mask;
    const size_t tail_bytes = static_cast<size_t>(tail_elems) << tp.bpp_log2;
    const size_t tile_bytes = size_t{1} << s.blk_size_log2;

    for (uint32_t z = 0; z < tp.nz; ++z) {
        const uint32_t zz = tp.z0 + z;
        const uint64_t slice = s.thick_3d ? (zz >> s.d_log2) : zz;
        uint32_t z_intra = (s.thick_3d && s.eq != nullptr) ? apply_equation(s.eq, s.blk_size_log2, 0u, 0u, zz) : 0u;
        if (s.xor_mode) {
            z_intra = apply_gfx10_xor_64k(z_intra, tp.pipe_bank_xor);
        }
        const uint64_t slice_base = tp.slice_stride * slice + tp.macro_offset;

        if (!tp.in_tail) {
            for (uint32_t y = 0; y < tp.by; ++y) {
                const uint32_t row_intra = y_intra_lut[y & tile_h_mask] ^ z_intra;
                const uint64_t row_blk =
                    (static_cast<uint64_t>(y >> s.h_log2) * tp.tiles_per_row) << s.blk_size_log2;
                auto* tile_ptr = surf_base + static_cast<size_t>(slice_base + row_blk);
                auto* lin_ptr = lin_base + (static_cast<size_t>(z) * tp.by + y) * tp.row_pitch;

                for (uint32_t tx = 0; tx < full_tiles; ++tx) {
                    for (uint32_t r = 0; r < runs_per_tile; ++r) {
                        const uint32_t off = x_run_lut[r] ^ row_intra;
                        if constexpr (kDetile) {
                            std::memcpy(lin_ptr, tile_ptr + off, kRunBytes);
                        } else {
                            std::memcpy(tile_ptr + off, lin_ptr, kRunBytes);
                        }
                        lin_ptr += kRunBytes;
                    }
                    tile_ptr += tile_bytes;
                }
                if (rem_x != 0u) {
                    for (uint32_t r = 0; r < full_rem_runs; ++r) {
                        const uint32_t off = x_run_lut[r] ^ row_intra;
                        if constexpr (kDetile) {
                            std::memcpy(lin_ptr, tile_ptr + off, kRunBytes);
                        } else {
                            std::memcpy(tile_ptr + off, lin_ptr, kRunBytes);
                        }
                        lin_ptr += kRunBytes;
                    }
                    if (tail_elems != 0u) {
                        const uint32_t off = x_run_lut[full_rem_runs] ^ row_intra;
                        if constexpr (kDetile) {
                            copy_element(lin_ptr, tile_ptr + off, tail_bytes);
                        } else {
                            copy_element(tile_ptr + off, lin_ptr, tail_bytes);
                        }
                    }
                }
            }
        } else {
            auto* tile_ptr = surf_base + static_cast<size_t>(slice_base);
            for (uint32_t y = 0; y < tp.by; ++y) {
                const uint32_t row_intra = y_intra_lut[(y + tp.tail_y) & tile_h_mask] ^ z_intra;
                auto* lin_ptr = lin_base + (static_cast<size_t>(z) * tp.by + y) * tp.row_pitch;
                for (uint32_t x = 0; x < tp.bx;) {
                    const uint32_t lx = (x + tp.tail_x) & tile_w_mask;
                    const uint32_t n = std::min(run_elems - (lx & run_mask), tp.bx - x);
                    const uint32_t off = x_intra_lut[lx] ^ row_intra;
                    const size_t copy_bytes = static_cast<size_t>(n) << tp.bpp_log2;
                    if constexpr (kDetile) {
                        copy_element(lin_ptr, tile_ptr + off, copy_bytes);
                    } else {
                        copy_element(tile_ptr + off, lin_ptr, copy_bytes);
                    }
                    lin_ptr += copy_bytes;
                    x += n;
                }
            }
        }
    }
}

// Zero-alloc tiled detile/tile kernel with XOR linearity folding and stack-resident axis LUTs.
// Returns nullptr on success or an error message if any access falls outside `surf_size`.
template <bool kDetile>
const char* run_tiled_copy(const TiledCopyParams& tp,
                           std::conditional_t<kDetile, uint8_t*, const uint8_t*> lin_base,
                           std::conditional_t<kDetile, const uint8_t*, uint8_t*> surf_base,
                           size_t surf_size,
                           bool dry_run = false) noexcept {
    if (tp.bx == 0u || tp.by == 0u || tp.nz == 0u) {
        return nullptr;
    }
    const TileShape& s = tp.shape;
    const uint32_t tile_w = 1u << s.w_log2;
    const uint32_t tile_h = 1u << s.h_log2;
    const uint32_t tile_w_mask = tile_w - 1u;
    const uint32_t tile_h_mask = tile_h - 1u;
    const uint32_t run_log2 = s.run_log2;
    const uint32_t run_elems = 1u << run_log2;
    const uint32_t run_mask = run_elems - 1u;
    const uint32_t run_bytes = run_elems << tp.bpp_log2;

    // Precompute per-axis intra-tile offsets once on the stack (at most 256 entries each).
    // Because X, Y, Z address bits are disjoint and apply_gfx10_xor_64k is affine-linear over XOR,
    // f(x | y | z) ^ seed == f(x) ^ f(y) ^ (f(z) ^ seed) holds bit-for-bit across all 64KB tiles.
    const bool safe_fast = tiled_copy_in_bounds(tp, surf_size);
    if (dry_run && safe_fast) {
        return nullptr;
    }

    uint32_t x_intra_lut[256];
    uint32_t x_run_lut[256];
    uint32_t y_intra_lut[256];

    if (tp.in_tail || !safe_fast) {
        for (uint32_t lx = 0; lx < tile_w; ++lx) {
            uint32_t v = s.eq != nullptr ? apply_equation(s.eq, s.blk_size_log2, lx, 0u, 0u)
                                         : deposit_bits(lx << tp.bpp_log2, s.x_mask);
            if (s.xor_mode) {
                v = apply_gfx10_xor_64k(v, 0u);
            }
            x_intra_lut[lx] = v;
        }
    } else {
        const uint32_t runs_per_tile = tile_w >> run_log2;
        for (uint32_t r = 0; r < runs_per_tile; ++r) {
            const uint32_t lx = r << run_log2;
            uint32_t v = s.eq != nullptr ? apply_equation(s.eq, s.blk_size_log2, lx, 0u, 0u)
                                         : deposit_bits(lx << tp.bpp_log2, s.x_mask);
            if (s.xor_mode) {
                v = apply_gfx10_xor_64k(v, 0u);
            }
            x_run_lut[r] = v;
        }
    }
    for (uint32_t ly = 0; ly < tile_h; ++ly) {
        uint32_t v = s.eq != nullptr ? apply_equation(s.eq, s.blk_size_log2, 0u, ly, 0u)
                                     : deposit_bits(ly, s.y_mask);
        if (s.xor_mode) {
            v = apply_gfx10_xor_64k(v, 0u);
        }
        y_intra_lut[ly] = v;
    }

    if (safe_fast) {
        const uint32_t* x_intra_ptr = tp.in_tail ? x_intra_lut : nullptr;
        const uint32_t* x_run_ptr = tp.in_tail ? nullptr : x_run_lut;
        switch (run_bytes) {
            case 4:  run_tiled_copy_fast<kDetile, 4u>(tp, x_intra_ptr, x_run_ptr, y_intra_lut, lin_base, surf_base); break;
            case 8:  run_tiled_copy_fast<kDetile, 8u>(tp, x_intra_ptr, x_run_ptr, y_intra_lut, lin_base, surf_base); break;
            case 16: run_tiled_copy_fast<kDetile, 16u>(tp, x_intra_ptr, x_run_ptr, y_intra_lut, lin_base, surf_base); break;
            case 32: run_tiled_copy_fast<kDetile, 32u>(tp, x_intra_ptr, x_run_ptr, y_intra_lut, lin_base, surf_base); break;
            default: break;
        }
        return nullptr;
    }

    // Bounds-checked fallback (only reached if the whole-mip upper bound exceeded surf_size).
    for (uint32_t z = 0; z < tp.nz; ++z) {
        const uint32_t zz = tp.z0 + z;
        const uint64_t slice = s.thick_3d ? (zz >> s.d_log2) : zz;
        uint32_t z_intra = (s.thick_3d && s.eq != nullptr) ? apply_equation(s.eq, s.blk_size_log2, 0u, 0u, zz) : 0u;
        if (s.xor_mode) {
            z_intra = apply_gfx10_xor_64k(z_intra, tp.pipe_bank_xor);
        }
        const uint64_t slice_base = tp.slice_stride * slice + tp.macro_offset;
        for (uint32_t y = 0; y < tp.by; ++y) {
            const uint32_t row_intra = y_intra_lut[(y + tp.tail_y) & tile_h_mask] ^ z_intra;
            const uint64_t row_blk =
                tp.in_tail ? 0ull : (static_cast<uint64_t>(y >> s.h_log2) * tp.tiles_per_row) << s.blk_size_log2;
            const uint64_t row_base = slice_base + row_blk;
            const size_t lin_row = (static_cast<size_t>(z) * tp.by + y) * tp.row_pitch;
            for (uint32_t x = 0; x < tp.bx;) {
                const uint32_t lx = (x + tp.tail_x) & tile_w_mask;
                const uint32_t n = std::min(run_elems - (lx & run_mask), tp.bx - x);
                const uint64_t col_blk = tp.in_tail ? 0ull : (static_cast<uint64_t>(x >> s.w_log2) << s.blk_size_log2);
                const uint64_t addr = row_base + col_blk + (x_intra_lut[lx] ^ row_intra);
                const size_t copy_bytes = static_cast<size_t>(n) << tp.bpp_log2;
                if (addr > surf_size || copy_bytes > surf_size - addr) {
                    return "tiled source offset out of bounds";
                }
                if (!dry_run) {
                    if constexpr (kDetile) {
                        copy_element(lin_base + lin_row + (static_cast<size_t>(x) << tp.bpp_log2),
                                     surf_base + static_cast<size_t>(addr), copy_bytes);
                    } else {
                        copy_element(surf_base + static_cast<size_t>(addr),
                                     lin_base + lin_row + (static_cast<size_t>(x) << tp.bpp_log2), copy_bytes);
                    }
                }
                x += n;
            }
        }
    }
    return nullptr;
}

}  // namespace

SwizzleMode decode_d3d12_layout(uint32_t d3d12_layout) noexcept {
    if (d3d12_layout <= 1u) {
        return SwizzleMode::Linear;
    }
    if (d3d12_layout >= 0x100u && d3d12_layout <= 0x11Fu) {
        return kXboxSwizzleTable[d3d12_layout & 0x1Fu];
    }
    return SwizzleMode::Unsupported;
}

FormatGeometry format_geometry(uint32_t dxgi_format) noexcept {
    return dxgi_format < kFormatGeometryTable.size() ? kFormatGeometryTable[dxgi_format]
                                                     : FormatGeometry{0, 0, 0, false, false};
}

bool is_swizzle_supported(SwizzleMode mode) noexcept {
    return classify_mode(mode).valid;
}

size_t tiled_byte_offset_2d(SwizzleMode mode, uint32_t bx, uint32_t by, uint32_t bytes_per_block,
                            uint32_t pitch_in_blocks) noexcept {
    return tiled_byte_offset_2d_xor(mode, bx, by, bytes_per_block, pitch_in_blocks, 0u);
}

size_t tiled_byte_offset_2d_xor(SwizzleMode mode, uint32_t bx, uint32_t by, uint32_t bytes_per_block,
                                uint32_t pitch_in_blocks, uint32_t pipe_bank_xor) noexcept {
    const SwizzleTraits traits = classify_mode(mode);
    const uint32_t bpp_log2 = bpp_to_log2(bytes_per_block);
    if (!traits.valid || bpp_log2 == 0xFFu) {
        return std::numeric_limits<size_t>::max();
    }

    if (traits.family == SwizzleFamily::Linear) {
        return (static_cast<size_t>(by) * static_cast<size_t>(pitch_in_blocks) + static_cast<size_t>(bx)) *
               static_cast<size_t>(bytes_per_block);
    }

    const TileShape shape = compute_tile_shape(traits, bpp_log2, /*is_3d=*/false);
    const uint32_t tile_w = 1u << shape.w_log2;
    const uint32_t eff_pitch = pitch_in_blocks > 0u ? pitch_in_blocks : tile_w;
    const uint32_t tiles_per_row = static_cast<uint32_t>(
        (static_cast<uint64_t>(eff_pitch) + tile_w - 1u) >> shape.w_log2);
    return tiled_byte_offset_shape(shape, bpp_log2, bx, by, /*bz=*/0u, tiles_per_row, /*tiles_per_col=*/1u,
                                   traits.xor_mode ? (pipe_bank_xor & 0xFFu) : 0u);
}

size_t tiled_footprint_bytes(const TextureLayoutDesc& desc, uint32_t mip) noexcept {
    const SubresourcePlan plan = plan_subresource(desc, mip);
    return plan.ok ? plan.tiled_total_bytes : 0u;
}

DetileResult detile_subresource(const TextureLayoutDesc& desc, uint32_t mip, const uint8_t* src,
                                size_t src_bytes, std::vector<uint8_t>& linear_out) {
    DetileResult res{};
    linear_out.clear();

    const SubresourcePlan plan = plan_subresource(desc, mip);
    if (!plan.ok) {
        res.error = plan.error;
        return res;
    }

    if (src == nullptr && plan.tiled_total_bytes > 0) {
        res.error = "null source pointer";
        return res;
    }

    if (src_bytes < plan.tiled_total_bytes) {
        res.error = "source buffer truncated for subresource footprint";
        return res;
    }

    linear_out.resize(plan.linear_total_bytes);

    if (plan.traits.family == SwizzleFamily::Linear) {
        const size_t src_slice_bytes = static_cast<size_t>(plan.src_row_pitch) * plan.blocks_y;
        const size_t dst_slice_bytes = static_cast<size_t>(plan.linear_row_pitch) * plan.blocks_y;
        for (uint32_t bz = 0; bz < plan.slices; ++bz) {
            const uint8_t* src_slice = src + static_cast<size_t>(bz) * src_slice_bytes;
            uint8_t* dst_slice = linear_out.data() + static_cast<size_t>(bz) * dst_slice_bytes;
            if (plan.src_row_pitch == plan.linear_row_pitch) {
                std::memcpy(dst_slice, src_slice, dst_slice_bytes);
            } else {
                for (uint32_t by = 0; by < plan.blocks_y; ++by) {
                    std::memcpy(dst_slice + static_cast<size_t>(by) * plan.linear_row_pitch,
                                src_slice + static_cast<size_t>(by) * plan.src_row_pitch,
                                plan.linear_row_pitch);
                }
            }
        }
    } else {
        TiledCopyParams tp{};
        tp.shape = plan.tile_shape;
        tp.bpp_log2 = plan.bpp_log2;
        tp.bpe = plan.fmt.bytes_per_block;
        tp.pipe_bank_xor = plan.pipe_bank_xor;
        tp.bx = plan.blocks_x;
        tp.by = plan.blocks_y;
        tp.z0 = 0u;
        tp.nz = plan.slices;
        tp.row_pitch = plan.linear_row_pitch;
        tp.tiles_per_row = plan.tiles_x;
        tp.slice_stride =
            (static_cast<uint64_t>(plan.tiles_x) * static_cast<uint64_t>(plan.tiles_y)) << plan.tile_shape.blk_size_log2;
        const char* err = run_tiled_copy<true>(tp, linear_out.data(), src, src_bytes);
        if (err != nullptr) {
            linear_out.clear();
            res.error = err;
            return res;
        }
    }

    res.ok = true;
    res.row_pitch_bytes = plan.linear_row_pitch;
    res.rows = plan.blocks_y;
    res.slices = plan.slices;
    res.tiled_bytes_consumed = plan.tiled_total_bytes;
    res.error = nullptr;
    return res;
}

bool tile_subresource_for_test(const TextureLayoutDesc& desc, uint32_t mip, const uint8_t* linear_src,
                               size_t linear_src_bytes, std::vector<uint8_t>& tiled_out) {
    tiled_out.clear();

    const SubresourcePlan plan = plan_subresource(desc, mip);
    if (!plan.ok) {
        return false;
    }
    if (linear_src == nullptr && plan.linear_total_bytes > 0) {
        return false;
    }
    if (linear_src_bytes < plan.linear_total_bytes) {
        return false;
    }

    tiled_out.assign(plan.tiled_total_bytes, 0u);

    if (plan.traits.family == SwizzleFamily::Linear) {
        const size_t src_slice_bytes = static_cast<size_t>(plan.linear_row_pitch) * plan.blocks_y;
        const size_t dst_slice_bytes = static_cast<size_t>(plan.src_row_pitch) * plan.blocks_y;
        for (uint32_t bz = 0; bz < plan.slices; ++bz) {
            const uint8_t* src_slice = linear_src + static_cast<size_t>(bz) * src_slice_bytes;
            uint8_t* dst_slice = tiled_out.data() + static_cast<size_t>(bz) * dst_slice_bytes;
            for (uint32_t by = 0; by < plan.blocks_y; ++by) {
                std::memcpy(dst_slice + static_cast<size_t>(by) * plan.src_row_pitch,
                            src_slice + static_cast<size_t>(by) * plan.linear_row_pitch,
                            plan.linear_row_pitch);
            }
        }
    } else {
        TiledCopyParams tp{};
        tp.shape = plan.tile_shape;
        tp.bpp_log2 = plan.bpp_log2;
        tp.bpe = plan.fmt.bytes_per_block;
        tp.pipe_bank_xor = plan.pipe_bank_xor;
        tp.bx = plan.blocks_x;
        tp.by = plan.blocks_y;
        tp.z0 = 0u;
        tp.nz = plan.slices;
        tp.row_pitch = plan.linear_row_pitch;
        tp.tiles_per_row = plan.tiles_x;
        tp.slice_stride =
            (static_cast<uint64_t>(plan.tiles_x) * static_cast<uint64_t>(plan.tiles_y)) << plan.tile_shape.blk_size_log2;
        if (run_tiled_copy<false>(tp, linear_src, tiled_out.data(), tiled_out.size()) != nullptr) {
            tiled_out.clear();
            return false;
        }
    }

    return true;
}

namespace {

constexpr uint32_t kMaxMips = 16;

uint32_t shift_ceil(uint32_t v, uint32_t s) noexcept {
    return s >= 32u ? 1u : std::max(1u, static_cast<uint32_t>((uint64_t{v} + (uint64_t{1} << s) - 1u) >> s));
}

uint64_t align_pow2(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

// The whole-surface layout of a tiled resource (see MipPlacement in the header).
struct ChainLayout {
    bool ok = false;
    const char* error = nullptr;
    TileShape shape{};
    FormatGeometry fmt{};
    uint32_t bpp_log2 = 0;
    uint32_t mips = 1;
    uint32_t bw = 1, bh = 1, bd = 1;  // block dimensions in elements
    uint64_t slice_stride = 0;        // bytes per slice (thin) or per block of slices (thick)
    uint64_t total_bytes = 0;
    uint32_t pitch[kMaxMips] = {};    // padded mip pitch in elements
    uint32_t height[kMaxMips] = {};   // padded mip height in elements
    uint64_t slice_bytes[kMaxMips] = {};
    uint64_t size_bytes[kMaxMips] = {};
    uint64_t offset[kMaxMips] = {};   // addrlib ADDR2_MIP_INFO::offset
    uint64_t macro_offset[kMaxMips] = {};
    bool in_tail[kMaxMips] = {};
    uint32_t tail_x[kMaxMips] = {};
    uint32_t tail_y[kMaxMips] = {};
    uint32_t pipe_bank_xor = 0;
    bool linear = false;  // console linear (ADDR_SW_LINEAR): pitched rows, no blocks
};

// The console linear layout (0x100 | SW_LINEAR) without an explicit pitch: placed by the same
// chain code as the tiled modes. Layouts 0 / 1 (D3D12 UNKNOWN / ROW_MAJOR) and explicit pitches
// keep the single-subresource path (mip 0 at the base, rows at pitch_bytes or tight).
bool is_console_linear(const TextureLayoutDesc& desc) noexcept {
    return desc.d3d12_layout == kConsoleLinearLayout && desc.pitch_bytes == 0u;
}

ChainLayout build_chain(const TextureLayoutDesc& desc) noexcept {
    ChainLayout c{};
    c.fmt = format_geometry(desc.dxgi_format);
    if (!c.fmt.supported) {
        c.error = "unsupported DXGI format";
        return c;
    }
    c.bpp_log2 = bpp_to_log2(c.fmt.bytes_per_block);
    const SwizzleTraits traits = classify_mode(decode_d3d12_layout(desc.d3d12_layout));
    c.linear = is_console_linear(desc);
    if (!traits.valid || (traits.family == SwizzleFamily::Linear && !c.linear)) {
        c.error = "not a tiled layout";
        return c;
    }
    if (desc.width == 0 || desc.height == 0 || desc.depth == 0) {
        c.error = "invalid texture dimensions";
        return c;
    }
    if (desc.depth > 1u && desc.array_size > 1u) {
        c.error = "3D textures have no array slices";
        return c;
    }
    c.pipe_bank_xor = traits.xor_mode ? (desc.pipe_bank_xor & 0xFFu) : 0u;
    c.mips = std::min(std::max(desc.mip_levels, 1u), kMaxMips);
    const uint64_t ew64 = (uint64_t{desc.width} + c.fmt.block_width - 1u) / c.fmt.block_width;
    const uint64_t eh64 = (uint64_t{desc.height} + c.fmt.block_height - 1u) / c.fmt.block_height;
    if (ew64 == 0u || eh64 == 0u || ew64 > std::numeric_limits<uint32_t>::max() ||
        eh64 > std::numeric_limits<uint32_t>::max()) {
        c.error = "surface element dimensions overflow";
        return c;
    }
    const uint32_t ew = static_cast<uint32_t>(ew64);
    const uint32_t eh = static_cast<uint32_t>(eh64);
    const uint32_t depth = desc.depth;
    const uint32_t layers = std::max(desc.array_size, 1u);
    if (c.linear) {
        // AMD addrlib Gfx10Lib::HwlComputeSurfaceInfoLinear, ADDR_SW_LINEAR: the pitch of every
        // mip is aligned to 256 bytes (256 / bytes-per-element elements), mip sizes are rounded up
        // (Gfx10Lib::GetMipSize: ShiftCeil of the element size), heights are not padded,
        // mips are stored smallest-first (mip 0 last), and each slice (array slice or 3D depth
        // slice) holds the whole chain: slice stride = chain size, surface = chain x slices.
        const uint64_t bpe = c.fmt.bytes_per_block;
        const uint32_t pitch_align = 256u / c.fmt.bytes_per_block;
        c.bw = pitch_align;
        c.bh = 1u;
        c.bd = 1u;
        uint64_t chain = 0;
        for (int32_t i = static_cast<int32_t>(c.mips) - 1; i >= 0; --i) {
            const uint32_t m = static_cast<uint32_t>(i);
            uint64_t pitch64 = 0;
            if (!checked_align_pow2_u64(shift_ceil(ew, m), pitch_align, &pitch64) ||
                pitch64 > std::numeric_limits<uint32_t>::max()) {
                c.error = "linear mip pitch overflow";
                return c;
            }
            c.pitch[m] = static_cast<uint32_t>(pitch64);
            c.height[m] = shift_ceil(eh, m);
            uint64_t row_bytes = 0;
            uint64_t slice_b = 0;
            uint64_t size_b = 0;
            if (!checked_mul_u64(pitch64, bpe, &row_bytes) ||
                !checked_mul_u64(row_bytes, c.height[m], &slice_b) ||
                !checked_mul_u64(slice_b, depth > 1u ? shift_ceil(depth, m) : 1u, &size_b)) {
                c.error = "linear mip footprint overflow";
                return c;
            }
            c.slice_bytes[m] = slice_b;
            c.size_bytes[m] = size_b;
            c.offset[m] = c.macro_offset[m] = chain;
            if (!checked_add_u64(chain, slice_b, &chain)) {
                c.error = "linear mip chain overflow";
                return c;
            }
        }
        c.slice_stride = chain;
        uint64_t depth_layers = 0;
        uint64_t total = 0;
        if (!checked_mul_u64(depth, layers, &depth_layers) ||
            !checked_mul_u64(chain, depth_layers, &total) ||
            total > std::numeric_limits<size_t>::max()) {
            c.error = "linear surface size overflow";
            return c;
        }
        c.total_bytes = total;
        c.ok = true;
        return c;
    }
    c.shape = compute_tile_shape(traits, c.bpp_log2, depth > 1u);
    const bool thick = c.shape.thick_3d;
    c.bw = 1u << c.shape.w_log2;
    c.bh = 1u << c.shape.h_log2;
    c.bd = thick ? (1u << c.shape.d_log2) : 1u;
    const uint32_t blk = c.shape.blk_size_log2;
    const uint64_t block_bytes = uint64_t{1} << blk;
    const uint64_t bpe = c.fmt.bytes_per_block;
    uint64_t num_slices = 0;
    if (thick) {
        if (!checked_align_pow2_u64(depth, c.bd, &num_slices)) {
            c.error = "3D depth alignment overflow";
            return c;
        }
    } else if (!checked_mul_u64(depth, layers, &num_slices)) {
        c.error = "surface slice count overflow";
        return c;
    }

    uint64_t chain = 0;
    if (blk == 8u) {
        // Micro-tiled (256B): mips smallest-first, each padded to whole blocks, no tail.
        for (int32_t i = static_cast<int32_t>(c.mips) - 1; i >= 0; --i) {
            const uint32_t w = shift_ceil(ew, static_cast<uint32_t>(i));
            const uint32_t h = shift_ceil(eh, static_cast<uint32_t>(i));
            uint64_t p64 = 0, h64 = 0, row_b = 0, slice_b = 0;
            if (!checked_align_pow2_u64(w, c.bw, &p64) || !checked_align_pow2_u64(h, c.bh, &h64) ||
                p64 > std::numeric_limits<uint32_t>::max() || h64 > std::numeric_limits<uint32_t>::max() ||
                !checked_mul_u64(p64, bpe, &row_b) || !checked_mul_u64(row_b, h64, &slice_b)) {
                c.error = "micro-tiled mip footprint overflow";
                return c;
            }
            c.pitch[i] = static_cast<uint32_t>(p64);
            c.height[i] = static_cast<uint32_t>(h64);
            c.macro_offset[i] = c.offset[i] = chain;
            c.slice_bytes[i] = c.size_bytes[i] = slice_b;
            if (!checked_add_u64(chain, slice_b, &chain)) {
                c.error = "micro-tiled mip chain overflow";
                return c;
            }
        }
    } else if (c.mips == 1u) {
        uint64_t p64 = 0, h64 = 0, row_b = 0, slice_b = 0, size_b = 0;
        if (!checked_align_pow2_u64(ew, c.bw, &p64) || !checked_align_pow2_u64(eh, c.bh, &h64) ||
            p64 > std::numeric_limits<uint32_t>::max() || h64 > std::numeric_limits<uint32_t>::max() ||
            !checked_mul_u64(p64, bpe, &row_b) || !checked_mul_u64(row_b, h64, &slice_b) ||
            !checked_mul_u64(slice_b, num_slices, &size_b)) {
            c.error = "tiled single-mip footprint overflow";
            return c;
        }
        c.pitch[0] = static_cast<uint32_t>(p64);
        c.height[0] = static_cast<uint32_t>(h64);
        c.slice_bytes[0] = slice_b;
        chain = slice_b;
        c.size_bytes[0] = size_b;
    } else {
        // Mip tail: the largest region that a mip may occupy in the tail block (addrlib
        // Lib::GetMipTailDim), and how many mips fit (Gfx10Lib::GetMaxNumMipsInTail).
        uint32_t tw = c.bw, th = c.bh;
        if (thick) {
            const uint32_t dim = blk % 3u;
            if (dim == 0u) {
                th >>= 1;
            } else if (dim == 1u) {
                tw >>= 1;
            }  // dim == 2 halves the depth, which IsInMipTail does not test
        } else {
            tw >>= 1;
        }
        const uint32_t eff = thick ? blk - (blk - 8u) / 3u : blk;
        const uint32_t max_mips_in_tail = eff <= 11u ? 1u + (1u << (eff - 9u)) : eff - 4u;
        uint32_t first_tail = c.mips;
        uint64_t mip_slice_size[kMaxMips] = {};
        for (uint32_t i = 0; i < c.mips; ++i) {
            const uint32_t w = shift_ceil(ew, i);
            const uint32_t h = shift_ceil(eh, i);
            if (w <= tw && h <= th && c.mips - i <= max_mips_in_tail) {
                first_tail = i;
                if (!checked_add_u64(chain, block_bytes / c.bd, &chain)) {
                    c.error = "tiled mip chain overflow";
                    return c;
                }
                break;
            }
            uint64_t p64 = 0, h64 = 0, row_b = 0, slice = 0, pad_d = 0, size_b = 0, mss = 0;
            const uint32_t d = thick ? shift_ceil(depth, i) : 1u;
            if (!checked_align_pow2_u64(w, c.bw, &p64) || !checked_align_pow2_u64(h, c.bh, &h64) ||
                p64 > std::numeric_limits<uint32_t>::max() || h64 > std::numeric_limits<uint32_t>::max() ||
                !checked_mul_u64(p64, bpe, &row_b) || !checked_mul_u64(row_b, h64, &slice) ||
                !checked_align_pow2_u64(d, c.bd, &pad_d) || !checked_mul_u64(slice, pad_d, &size_b) ||
                !checked_mul_u64(slice, c.bd, &mss) || !checked_add_u64(chain, slice, &chain)) {
                c.error = "tiled mip footprint overflow";
                return c;
            }
            c.pitch[i] = static_cast<uint32_t>(p64);
            c.height[i] = static_cast<uint32_t>(h64);
            c.slice_bytes[i] = slice;
            c.size_bytes[i] = size_b;
            mip_slice_size[i] = mss;
        }
        const uint32_t b256d = c.shape.b256d;
        uint32_t tail_depth_blocks = 1;
        uint64_t macro = 0;
        uint64_t offset = 0;
        if (first_tail != c.mips) {
            const uint32_t tail_depth = thick ? shift_ceil(depth, first_tail) : 1u;
            uint64_t pad_tail_d = 0;
            if (!checked_align_pow2_u64(tail_depth, c.bd, &pad_tail_d) ||
                !checked_mul_u64(block_bytes / c.bd, pad_tail_d, &offset)) {
                c.error = "mip tail offset overflow";
                return c;
            }
            macro = block_bytes;
            if (thick) {
                uint64_t pad_256d = 0;
                if (!checked_align_pow2_u64(tail_depth, uint64_t{1} << b256d, &pad_256d) ||
                    (pad_256d >> b256d) > std::numeric_limits<uint32_t>::max()) {
                    c.error = "3D mip tail depth overflow";
                    return c;
                }
                tail_depth_blocks = static_cast<uint32_t>(pad_256d >> b256d);
            }
        }
        for (int32_t i = static_cast<int32_t>(first_tail) - 1; i >= 0; --i) {
            c.macro_offset[i] = macro;
            c.offset[i] = offset;
            if (!checked_add_u64(macro, mip_slice_size[i], &macro) ||
                !checked_add_u64(offset, c.size_bytes[i], &offset)) {
                c.error = "tiled mip offset overflow";
                return c;
            }
        }
        // Tail mips: placed by coordinate inside the block (Gfx10Lib::ComputeSurfaceInfoMacroTiled).
        const uint32_t b256w = c.shape.b256w;
        const uint32_t b256h = c.shape.b256h;
        for (uint32_t i = first_tail; i < c.mips; ++i) {
            const uint32_t m = max_mips_in_tail - 1u - (i - first_tail);
            const uint32_t off = m > 6u ? (16u << m) : (m << 8);
            uint32_t mx = ((off >> 9) & 1u) | ((off >> 10) & 2u) | ((off >> 11) & 4u) | ((off >> 12) & 8u) |
                          ((off >> 13) & 16u) | ((off >> 14) & 32u);
            uint32_t my = ((off >> 8) & 1u) | ((off >> 9) & 2u) | ((off >> 10) & 4u) | ((off >> 11) & 8u) |
                          ((off >> 12) & 16u) | ((off >> 13) & 32u);
            if (blk & 1u) {
                std::swap(mx, my);
                if (c.bpp_log2 & 1u) {
                    my = (my << 1) | (mx & 1u);
                    mx >>= 1;
                }
            }
            c.in_tail[i] = true;
            c.tail_x[i] = mx << b256w;
            c.tail_y[i] = my << b256h;
            c.macro_offset[i] = 0;
            c.offset[i] = uint64_t{off} * tail_depth_blocks;
            // Tail mip pitch/height: the tail region, halved per level down to one 256 B block.
            const uint32_t level = i - first_tail;
            c.pitch[i] = std::max(tw >> level, 1u << b256w);
            c.height[i] = std::max(th >> level, 1u << b256h);
            c.slice_bytes[i] = uint64_t{c.pitch[i]} * c.height[i] * bpe;
            c.size_bytes[i] = c.slice_bytes[i] * (thick ? (uint64_t{tail_depth_blocks} << b256d) : 1u);
        }
    }
    uint64_t stride = 0;
    uint64_t total = 0;
    if (!checked_mul_u64(chain, thick ? c.bd : 1u, &stride) ||
        !checked_mul_u64(chain, num_slices, &total) ||
        total > std::numeric_limits<size_t>::max()) {
        c.error = "tiled surface size overflow";
        return c;
    }
    c.slice_stride = stride;
    c.total_bytes = total;
    c.ok = true;
    return c;
}

uint64_t chain_address(const ChainLayout& c, uint32_t mip, uint32_t x, uint32_t y, uint32_t z) noexcept {
    if (c.linear) {
        return c.slice_stride * z + c.offset[mip] +
               (uint64_t{y} * c.pitch[mip] + x) * c.fmt.bytes_per_block;
    }
    const TileShape& s = c.shape;
    const uint32_t tx = x + c.tail_x[mip];
    const uint32_t ty = y + c.tail_y[mip];
    uint32_t intra = 0;
    if (s.eq != nullptr) {
        intra = apply_equation(s.eq, s.blk_size_log2, tx, ty, s.thick_3d ? z : 0u);
    } else {
        intra = deposit_bits((tx & (c.bw - 1u)) << c.bpp_log2, s.x_mask) | deposit_bits(ty & (c.bh - 1u), s.y_mask);
    }
    if (s.xor_mode) {
        intra = apply_gfx10_xor_64k(intra, c.pipe_bank_xor);
    }
    const uint64_t slice = s.thick_3d ? (z >> s.d_log2) : z;
    const uint64_t blk_index =
        c.in_tail[mip] ? 0u : uint64_t{y >> s.h_log2} * (c.pitch[mip] >> s.w_log2) + (x >> s.w_log2);
    return c.slice_stride * slice + c.macro_offset[mip] + (blk_index << s.blk_size_log2) + intra;
}

// Linear layouts outside the chain code (D3D12 UNKNOWN / ROW_MAJOR, or an explicit pitch).
bool is_linear_layout(const TextureLayoutDesc& desc) noexcept {
    return classify_mode(decode_d3d12_layout(desc.d3d12_layout)).family == SwizzleFamily::Linear &&
           !is_console_linear(desc);
}

}  // namespace

MipPlacement mip_placement(const TextureLayoutDesc& desc, uint32_t mip) noexcept {
    MipPlacement p{};
    if (is_linear_layout(desc)) {
        if (mip != 0u) {
            p.error = "linear mip chains are not modelled (mip 0 only)";
            return p;
        }
        if (desc.depth > 1u && desc.array_size > 1u) {
            p.error = "3D textures have no array slices";
            return p;
        }
        const uint64_t fp = tiled_footprint_bytes(desc, 0u);
        uint64_t total = 0;
        if (fp == 0u || !checked_mul_u64(fp, std::max(desc.array_size, 1u), &total) ||
            total > std::numeric_limits<size_t>::max()) {
            p.error = "unsupported linear subresource";
            return p;
        }
        p.surface_bytes = total;
        p.ok = true;
        return p;
    }
    const ChainLayout c = build_chain(desc);
    if (!c.ok || mip >= c.mips) {
        p.error = c.ok ? "mip level out of range" : c.error;
        return p;
    }
    p.surface_bytes = c.total_bytes;
    p.macro_block_offset = c.macro_offset[mip];
    p.in_tail = c.in_tail[mip];
    p.tail_x = c.tail_x[mip];
    p.tail_y = c.tail_y[mip];
    p.pitch_elements = c.pitch[mip];
    p.height_elements = c.height[mip];
    p.slice_bytes = c.slice_bytes[mip];
    p.size_bytes = c.size_bytes[mip];
    p.offset_bytes = c.offset[mip];
    p.block_bytes = c.linear ? kConsoleLinearAlignment : uint64_t{1} << c.shape.blk_size_log2;
    p.ok = true;
    return p;
}

TileMap tile_map(const TextureLayoutDesc& desc) noexcept {
    TileMap t{};
    if (is_linear_layout(desc)) {
        return t;
    }
    const ChainLayout c = build_chain(desc);
    if (!c.ok) {
        return t;
    }
    t.mips = std::min(c.mips, kMaxTileMapMips);
    t.block_bytes = c.linear ? kConsoleLinearAlignment : uint64_t{1} << c.shape.blk_size_log2;
    t.block_width = c.bw;
    t.block_height = c.bh;
    t.block_depth = c.bd;
    t.standard_mips = 0;
    while (t.standard_mips < t.mips && !c.in_tail[t.standard_mips]) {
        t.start_tile[t.standard_mips] = c.macro_offset[t.standard_mips] / t.block_bytes;
        ++t.standard_mips;
    }
    t.packed_mips = t.mips - t.standard_mips;
    if (t.packed_mips != 0u) {
        if (c.shape.thick_3d) {
            const uint32_t tail_depth = shift_ceil(desc.depth, t.standard_mips);
            uint64_t pad_tail_d = 0;
            if (!checked_align_pow2_u64(tail_depth, c.bd, &pad_tail_d) ||
                (pad_tail_d / c.bd) > std::numeric_limits<uint32_t>::max()) {
                return TileMap{};
            }
            t.tail_tiles = static_cast<uint32_t>(pad_tail_d / c.bd);
        } else {
            t.tail_tiles = 1u;
        }
    } else {
        t.tail_tiles = 0u;
    }
    t.tail_start_tile = t.packed_mips != 0u ? c.macro_offset[t.standard_mips] / t.block_bytes : 0u;
    t.total_tiles = c.total_bytes / t.block_bytes;
    t.slice_tiles = (c.shape.thick_3d || desc.array_size <= 1u) ? t.total_tiles : t.total_tiles / desc.array_size;
    t.ok = true;
    return t;
}

uint64_t surface_element_offset(const TextureLayoutDesc& desc, uint32_t mip, uint32_t x, uint32_t y,
                                uint32_t z) noexcept {
    if (is_linear_layout(desc)) {
        return UINT64_MAX;
    }
    const ChainLayout c = build_chain(desc);
    if (!c.ok || mip >= c.mips) {
        return UINT64_MAX;
    }
    const uint32_t mip_w = std::max(1u, desc.width >> std::min(mip, 31u));
    const uint32_t mip_h = std::max(1u, desc.height >> std::min(mip, 31u));
    const uint32_t mip_d = std::max(1u, desc.depth >> std::min(mip, 31u));
    const uint64_t bx = (uint64_t{mip_w} + c.fmt.block_width - 1u) / c.fmt.block_width;
    const uint64_t by = (uint64_t{mip_h} + c.fmt.block_height - 1u) / c.fmt.block_height;
    const uint32_t nz = desc.depth > 1u ? mip_d : std::max(desc.array_size, 1u);
    if (x >= bx || y >= by || z >= nz) {
        return UINT64_MAX;
    }
    const uint64_t addr = chain_address(c, mip, x, y, z);
    if (addr > c.total_bytes || c.fmt.bytes_per_block > c.total_bytes - addr) {
        return UINT64_MAX;
    }
    return addr;
}

size_t surface_bytes(const TextureLayoutDesc& desc) noexcept {
    const MipPlacement p = mip_placement(desc, 0u);
    return p.ok ? static_cast<size_t>(p.surface_bytes) : 0u;
}

namespace {

constexpr uint32_t kAllSlices = 0xFFFFFFFFu;

struct PreparedSurfaceMip {
    ChainLayout c{};
    uint32_t z0 = 0;
    uint32_t nz = 0;
    uint32_t bx = 0;
    uint32_t by = 0;
    uint32_t bpe = 0;
    uint32_t row_pitch = 0;
    size_t linear_size = 0;
};

const char* prepare_surface_mip(const TextureLayoutDesc& desc, uint32_t mip, uint32_t array_slice,
                                size_t surface_size, PreparedSurfaceMip* out) noexcept {
    out->c = build_chain(desc);
    if (!out->c.ok) {
        return out->c.error;
    }
    if (mip >= out->c.mips) {
        return "mip level out of range";
    }
    if (surface_size < out->c.total_bytes) {
        return "source buffer truncated for surface footprint";
    }
    const uint32_t mip_w = std::max(1u, desc.width >> std::min(mip, 31u));
    const uint32_t mip_h = std::max(1u, desc.height >> std::min(mip, 31u));
    const uint32_t mip_d = std::max(1u, desc.depth >> std::min(mip, 31u));
    const uint32_t layers = std::max(desc.array_size, 1u);
    uint32_t z0 = 0;
    uint32_t nz = 0;
    if (desc.depth > 1u) {
        if (array_slice != 0u && array_slice != kAllSlices) {
            return "3D textures have no array slices";
        }
        nz = mip_d;
    } else if (array_slice == kAllSlices) {
        nz = layers;
    } else {
        if (array_slice >= layers) {
            return "array slice out of range";
        }
        z0 = array_slice;
        nz = 1;
    }
    const uint64_t bx64 = (uint64_t{mip_w} + out->c.fmt.block_width - 1u) / out->c.fmt.block_width;
    const uint64_t by64 = (uint64_t{mip_h} + out->c.fmt.block_height - 1u) / out->c.fmt.block_height;
    const uint32_t bpe = out->c.fmt.bytes_per_block;
    uint64_t row_pitch64 = 0;
    uint64_t slice_linear64 = 0;
    uint64_t linear_size64 = 0;
    if (bx64 == 0u || by64 == 0u || bx64 > std::numeric_limits<uint32_t>::max() ||
        by64 > std::numeric_limits<uint32_t>::max() ||
        !checked_mul_u64(bx64, bpe, &row_pitch64) || row_pitch64 > std::numeric_limits<uint32_t>::max() ||
        !checked_mul_u64(row_pitch64, by64, &slice_linear64) ||
        !checked_mul_u64(slice_linear64, nz, &linear_size64) ||
        linear_size64 > std::numeric_limits<size_t>::max()) {
        return "linear output size overflow";
    }
    const uint32_t bx = static_cast<uint32_t>(bx64);
    const uint32_t by = static_cast<uint32_t>(by64);
    out->z0 = z0;
    out->nz = nz;
    out->bx = bx;
    out->by = by;
    out->bpe = bpe;
    out->row_pitch = static_cast<uint32_t>(row_pitch64);
    out->linear_size = static_cast<size_t>(linear_size64);

    if (out->c.linear && by > 0u && out->row_pitch > 0u) {
        const uint64_t src_row_pitch = uint64_t{out->c.pitch[mip]} * bpe;
        uint64_t last_row_off = 0;
        if (!checked_mul_u64(uint64_t{by - 1u}, src_row_pitch, &last_row_off)) {
            return "tiled source offset out of bounds";
        }
        for (uint32_t z = 0; z < nz; ++z) {
            uint64_t slice_off = 0;
            if (!checked_mul_u64(out->c.slice_stride, uint64_t{z0} + z, &slice_off) ||
                out->c.offset[mip] > std::numeric_limits<uint64_t>::max() - slice_off) {
                return "tiled source offset out of bounds";
            }
            const uint64_t slice_base = slice_off + out->c.offset[mip];
            if (slice_base > surface_size || last_row_off > surface_size - slice_base ||
                out->row_pitch > surface_size - slice_base - last_row_off) {
                return "tiled source offset out of bounds";
            }
        }
    }
    return nullptr;
}

// Shared zero-alloc copy for the surface detile/tile functions. Console-linear surfaces (layout
// 0x100) copy whole slices or rows; tiled surfaces delegate to run_tiled_copy with stack-resident
// axis LUTs, XOR linearity folding, and compile-time-sized run copies.
template <bool kDetile>
const char* copy_surface_mip(const PreparedSurfaceMip& p, uint32_t mip, size_t surface_size,
                             std::conditional_t<kDetile, uint8_t*, const uint8_t*> lin_base,
                             std::conditional_t<kDetile, const uint8_t*, uint8_t*> surf_base,
                             bool dry_run = false) noexcept {
    const ChainLayout& c = p.c;
    if (c.linear) {
        if (dry_run || p.by == 0u || p.row_pitch == 0u) {
            return nullptr;
        }
        const uint64_t src_row_pitch = uint64_t{c.pitch[mip]} * p.bpe;
        const size_t copy_row_bytes = p.row_pitch;
        const size_t slice_linear_bytes = static_cast<size_t>(p.by) * copy_row_bytes;
        for (uint32_t z = 0; z < p.nz; ++z) {
            const uint64_t slice_base = c.slice_stride * (uint64_t{p.z0} + z) + c.offset[mip];
            if (src_row_pitch == copy_row_bytes) {
                if constexpr (kDetile) {
                    std::memcpy(lin_base + static_cast<size_t>(z) * slice_linear_bytes,
                                surf_base + static_cast<size_t>(slice_base), slice_linear_bytes);
                } else {
                    std::memcpy(surf_base + static_cast<size_t>(slice_base),
                                lin_base + static_cast<size_t>(z) * slice_linear_bytes, slice_linear_bytes);
                }
            } else {
                for (uint32_t y = 0; y < p.by; ++y) {
                    const size_t lin_off = (static_cast<size_t>(z) * p.by + y) * copy_row_bytes;
                    const size_t surf_off = static_cast<size_t>(slice_base + uint64_t{y} * src_row_pitch);
                    if constexpr (kDetile) {
                        std::memcpy(lin_base + lin_off, surf_base + surf_off, copy_row_bytes);
                    } else {
                        std::memcpy(surf_base + surf_off, lin_base + lin_off, copy_row_bytes);
                    }
                }
            }
        }
        return nullptr;
    }
    TiledCopyParams tp{};
    tp.shape = c.shape;
    tp.bpp_log2 = c.bpp_log2;
    tp.bpe = p.bpe;
    tp.pipe_bank_xor = c.pipe_bank_xor;
    tp.bx = p.bx;
    tp.by = p.by;
    tp.z0 = p.z0;
    tp.nz = p.nz;
    tp.row_pitch = p.row_pitch;
    tp.tail_x = c.tail_x[mip];
    tp.tail_y = c.tail_y[mip];
    tp.in_tail = c.in_tail[mip];
    tp.slice_stride = c.slice_stride;
    tp.macro_offset = c.macro_offset[mip];
    tp.tiles_per_row = c.in_tail[mip] ? 0u : (c.pitch[mip] >> c.shape.w_log2);
    return run_tiled_copy<kDetile>(tp, lin_base, surf_base, surface_size, dry_run);
}

// Linear layouts: mip 0 at the base. Array slices only where every candidate linear rule gives
// the same slice stride (one mip; rows a multiple of 256 B, or an explicit pitch).
DetileResult detile_linear(const TextureLayoutDesc& desc, uint32_t mip, uint32_t array_slice, const uint8_t* surface,
                           size_t surface_size, std::vector<uint8_t>& linear_out) {
    DetileResult res{};
    linear_out.clear();
    if (mip != 0u) {
        res.error = "linear mip chains are not modelled (mip 0 only)";
        return res;
    }
    const uint32_t layers = std::max(desc.array_size, 1u);
    if (desc.depth > 1u && layers > 1u) {
        res.error = "3D textures have no array slices";
        return res;
    }
    const bool all = array_slice == kAllSlices;
    if (!all && array_slice >= layers) {
        res.error = "array slice out of range";
        return res;
    }
    if (layers == 1u || (!all && array_slice == 0u)) {
        return detile_subresource(desc, 0u, surface, surface_size, linear_out);
    }
    const SubresourcePlan plan = plan_subresource(desc, 0u);
    if (!plan.ok) {
        res.error = plan.error;
        return res;
    }
    if (desc.depth > 1u || std::max(desc.mip_levels, 1u) > 1u ||
        (desc.pitch_bytes == 0u && (plan.linear_row_pitch % 256u) != 0u)) {
        res.error = "linear array slice stride is not modelled";
        return res;
    }
    const size_t stride = plan.tiled_total_bytes;
    const uint32_t first = all ? 0u : array_slice;
    const uint32_t count = all ? layers : 1u;
    uint64_t consumed64 = 0;
    if (!checked_mul_u64(stride, uint64_t{first} + count, &consumed64) ||
        consumed64 > std::numeric_limits<size_t>::max()) {
        res.error = "linear source footprint overflow";
        return res;
    }
    if (surface == nullptr || consumed64 > surface_size) {
        res.error = "source buffer truncated for surface footprint";
        return res;
    }
    uint64_t total_out64 = 0;
    if (!checked_mul_u64(plan.linear_total_bytes, count, &total_out64) ||
        total_out64 > std::numeric_limits<size_t>::max()) {
        res.error = "linear output size overflow";
        return res;
    }
    linear_out.resize(static_cast<size_t>(total_out64));
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* src_slice = surface + static_cast<size_t>(stride) * (first + i);
        uint8_t* dst_slice = linear_out.data() + static_cast<size_t>(plan.linear_total_bytes) * i;
        if (plan.src_row_pitch == plan.linear_row_pitch) {
            std::memcpy(dst_slice, src_slice, plan.linear_total_bytes);
        } else {
            for (uint32_t by = 0; by < plan.blocks_y; ++by) {
                std::memcpy(dst_slice + static_cast<size_t>(by) * plan.linear_row_pitch,
                            src_slice + static_cast<size_t>(by) * plan.src_row_pitch,
                            plan.linear_row_pitch);
            }
        }
    }
    res.ok = true;
    res.row_pitch_bytes = plan.linear_row_pitch;
    res.rows = plan.blocks_y;
    res.slices = count;
    res.tiled_bytes_consumed = static_cast<size_t>(consumed64);
    return res;
}

DetileResult detile_surface_impl(const TextureLayoutDesc& desc, uint32_t mip, uint32_t array_slice,
                                 const uint8_t* surface, size_t surface_size, std::vector<uint8_t>& linear_out) {
    if (is_linear_layout(desc)) {
        return detile_linear(desc, mip, array_slice, surface, surface_size, linear_out);
    }
    DetileResult res{};
    linear_out.clear();
    if (surface == nullptr) {
        res.error = "null source pointer";
        return res;
    }
    PreparedSurfaceMip p{};
    const char* err = prepare_surface_mip(desc, mip, array_slice, surface_size, &p);
    if (err != nullptr) {
        linear_out.clear();
        res.error = err;
        return res;
    }
    // One walk validates and copies (console-linear bounds are already checked per slice in
    // prepare_surface_mip; on a tiled out-of-bounds element, partial output is dropped).
    linear_out.resize(p.linear_size);
    err = copy_surface_mip<true>(p, mip, surface_size, linear_out.data(), surface);
    if (err != nullptr) {
        linear_out.clear();
        res.error = err;
        return res;
    }
    res.ok = true;
    res.row_pitch_bytes = p.row_pitch;
    res.rows = p.by;
    res.slices = p.nz;
    res.tiled_bytes_consumed = static_cast<size_t>(p.c.total_bytes);
    return res;
}

bool tile_surface_impl(const TextureLayoutDesc& desc, uint32_t mip, uint32_t array_slice, const uint8_t* linear_src,
                       size_t linear_src_bytes, uint8_t* surface, size_t surface_size) {
    if (linear_src == nullptr || surface == nullptr || is_linear_layout(desc)) {
        return false;
    }
    PreparedSurfaceMip p{};
    const char* err = prepare_surface_mip(desc, mip, array_slice, surface_size, &p);
    if (err != nullptr || linear_src_bytes < p.linear_size) {
        return false;
    }
    if (!p.c.linear) {
        // O(1) when tiled_copy_in_bounds proves the whole mip fits; otherwise dry-runs before mutating.
        err = copy_surface_mip<false>(p, mip, surface_size, linear_src, surface, /*dry_run=*/true);
        if (err != nullptr) {
            return false;
        }
    }
    copy_surface_mip<false>(p, mip, surface_size, linear_src, surface, /*dry_run=*/false);
    return true;
}

}  // namespace

DetileResult detile_from_surface(const TextureLayoutDesc& desc, uint32_t mip, const uint8_t* surface,
                                 size_t surface_size, std::vector<uint8_t>& linear_out) {
    return detile_surface_impl(desc, mip, kAllSlices, surface, surface_size, linear_out);
}

DetileResult detile_surface_subresource(const TextureLayoutDesc& desc, uint32_t mip, uint32_t array_slice,
                                        const uint8_t* surface, size_t surface_size,
                                        std::vector<uint8_t>& linear_out) {
    if (array_slice == kAllSlices) {
        linear_out.clear();
        DetileResult r{};
        r.error = "array slice out of range";
        return r;
    }
    return detile_surface_impl(desc, mip, array_slice, surface, surface_size, linear_out);
}

bool tile_into_surface(const TextureLayoutDesc& desc, uint32_t mip, const uint8_t* linear_src,
                       size_t linear_src_bytes, uint8_t* surface, size_t surface_size) {
    return tile_surface_impl(desc, mip, kAllSlices, linear_src, linear_src_bytes, surface, surface_size);
}

bool tile_surface_subresource(const TextureLayoutDesc& desc, uint32_t mip, uint32_t array_slice,
                              const uint8_t* linear_src, size_t linear_src_bytes, uint8_t* surface,
                              size_t surface_size) {
    return array_slice != kAllSlices &&
           tile_surface_impl(desc, mip, array_slice, linear_src, linear_src_bytes, surface, surface_size);
}

bool tile_into_surface_for_test(const TextureLayoutDesc& desc, uint32_t mip, const uint8_t* linear_src,
                                size_t linear_src_bytes, std::vector<uint8_t>& surface) {
    const size_t need = surface_bytes(desc);
    if (need == 0u || linear_src == nullptr) {
        return false;
    }
    if (surface.size() < need) {
        surface.resize(need, 0u);
    }
    if (is_linear_layout(desc)) {
        std::vector<uint8_t> tiled;
        if (mip != 0u || !tile_subresource_for_test(desc, 0u, linear_src, linear_src_bytes, tiled)) {
            return false;
        }
        std::memcpy(surface.data(), tiled.data(), tiled.size());
        return true;
    }
    return tile_surface_impl(desc, mip, kAllSlices, linear_src, linear_src_bytes, surface.data(), surface.size());
}

PlanarSplit depth_stencil_planes(uint32_t f) noexcept {
    PlanarSplit r;
    if ((f >= 19u && f <= 22u) || (f >= 44u && f <= 47u)) {
        r.planes = 2;
        r.format[0] = 41u;  // R32_FLOAT
        r.format[1] = 62u;  // R8_UINT
    } else if (f >= 118u && f <= 120u) {
        r.planes = 2;
        r.format[0] = 56u;  // R16_UNORM
        r.format[1] = 62u;
    }
    return r;
}

uint32_t suggest_swizzle_mode(const SuggestSwizzleDesc& s) noexcept {
    const uint32_t linear = kConsoleLinearLayout;
    if (s.dimension != 2u && s.dimension != 3u) {
        return linear;  // 1D (and anything unknown): console linear
    }
    if (s.width == 0u || s.height == 0u || s.depth_or_array_size == 0u) {
        return linear;
    }
    const PlanarSplit split = depth_stencil_planes(s.dxgi_format);
    const bool depth = s.depth_stencil || split.planes == 2u || s.dxgi_format == 40u || s.dxgi_format == 55u;
    const bool is3d = s.dimension == 3u;
    const bool msaa = s.sample_count > 1u;
    TextureLayoutDesc g;
    g.dxgi_format = split.planes == 2u ? split.format[0] : s.dxgi_format;
    g.width = s.width;
    g.height = s.height;
    g.depth = is3d ? s.depth_or_array_size : 1u;
    g.mip_levels = s.mip_levels;
    if (g.mip_levels == 0u) {
        uint32_t m = std::max({g.width, g.height, g.depth});
        g.mip_levels = 1u;
        while (m > 1u) {
            m >>= 1;
            ++g.mip_levels;
        }
    }
    // Candidate S blocks (256 B, 4 KiB, 64 KiB); the padded size of a surface depends on the block
    // shape only, not on the family.
    const uint32_t base[3] = {0x101u, 0x105u, 0x109u};
    uint64_t pad[3] = {};
    uint64_t best = 0;
    for (int i = 0; i < 3; ++i) {
        if (i == 0 && (is3d || msaa || depth)) {
            continue;  // no thick / MSAA / depth 256 B block
        }
        g.d3d12_layout = base[i];
        pad[i] = surface_bytes(g);
        if (pad[i] != 0u && (best == 0u || pad[i] < best)) {
            best = pad[i];
        }
    }
    if (best == 0u) {
        return linear;  // unsupported format
    }
    int pick = -1;
    for (int i = 2; i >= 0 && pick < 0; --i) {
        if (pad[i] != 0u && (best > std::numeric_limits<uint64_t>::max() / 2u || pad[i] <= 2u * best)) {
            pick = i;
        }
    }
    if (is3d) {
        return base[pick];
    }
    if (depth) {
        return base[pick] - 1u;  // 4KB_Z = 0x104, 64KB_Z = 0x108
    }
    if (s.render_target || msaa) {
        return base[pick] + 2u;  // 256B_R = 0x103, 4KB_R = 0x107, 64KB_R = 0x10B
    }
    return base[pick];
}

}  // namespace playgta6::gpu::gfx10
