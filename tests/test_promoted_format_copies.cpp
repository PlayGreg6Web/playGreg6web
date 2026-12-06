// Unit & integration tests for promoted/substitute texture format upload/copy conversions,
// B5G6R5_UNORM mapping, resource_wgpu_format created_format preference, and inverted viewport
// depth handling (Wave 2 / R5 Bug 4 & Bug 5, #2419).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/promoted_copy_convert.h"
#include "gpu/pso_cache.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

using namespace playgta6;
using namespace playgta6::guest;
namespace com = playgta6::guest::com;
namespace dg = playgta6::gpu::d3d12_guest;
namespace dx = playgta6::gpu::d3d12_xs_exports;
namespace pcc = playgta6::gpu::promoted_copy_convert;
namespace pso = playgta6::gpu::pso;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_promoted_format_copies.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct Packet {
    GpuOpcode opcode{};
    std::vector<uint8_t> payload;
};

template <typename T>
T payload_as(const Packet& p) {
    T v{};
    if (p.payload.size() >= sizeof(T)) {
        std::memcpy(&v, p.payload.data(), sizeof(T));
    }
    return v;
}

std::vector<Packet> parse_packets(const std::vector<uint8_t>& buf, size_t from = 0) {
    std::vector<Packet> out;
    size_t pos = from;
    while (pos + sizeof(GpuPacketHeader) <= buf.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, buf.data() + pos, sizeof(h));
        pos += sizeof(h);
        if (pos + h.payload_bytes > buf.size()) {
            break;
        }
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(buf.data() + pos, buf.data() + pos + h.payload_bytes);
        out.push_back(std::move(p));
        pos += h.payload_bytes;
    }
    return out;
}

uint16_t read_u16(const uint8_t* p, size_t offset) {
    uint16_t v = 0;
    std::memcpy(&v, p + offset, 2);
    return v;
}

float read_f32(const uint8_t* p, size_t offset) {
    float v = 0.0f;
    std::memcpy(&v, p + offset, 4);
    return v;
}

// =================================================================================================
// Part 1: Pure bit-level conversion unit tests
// =================================================================================================

void test_b5g6r5_mapping_and_conversion() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    // describe_dxgi(B5G6R5_UNORM) via map_texture_format returns promoted Rgba8Unorm.
    for (uint32_t features : {0u, pso::WgpuFeature::All}) {
        for (pso::FormatUsage usage : {pso::FormatUsage::Sampled, pso::FormatUsage::RenderTarget}) {
            const pso::TextureFormatMapping m = pso::map_texture_format(D::B5G6R5_UNORM, usage, features);
            CHECK(m.supported());
            CHECK(m.format == F::Rgba8Unorm);
            CHECK(m.required_features == 0u);
            CHECK(m.diagnostics == (pso::FormatDiag::FeatureFallback | pso::FormatDiag::NeedsCpuConversion));
        }
        CHECK(!pso::map_texture_format(D::B5G6R5_UNORM, pso::FormatUsage::DepthStencil, features).supported());
    }

    const auto spec = pcc::classify(D::B5G6R5_UNORM, F::Rgba8Unorm);
    CHECK(spec.active());
    CHECK(spec.src_bpp == 2u && spec.dst_bpp == 4u);

    // Pack: R5 [15:11], G6 [10:5], B5 [4:0]
    const uint16_t pixels[4] = {
        0x0000u,                                  // (0, 0, 0) -> (0, 0, 0, 255)
        0xFFFFu,                                  // (31, 63, 31) -> (255, 255, 255, 255)
        static_cast<uint16_t>((31u << 11) | 0u),  // pure red -> (255, 0, 0, 255)
        static_cast<uint16_t>((16u << 11) | (32u << 5) | 1u),  // R=16->132, G=32->130, B=1->8
    };
    uint8_t dst[16] = {};
    CHECK(pcc::convert_texels(spec.kind, reinterpret_cast<const uint8_t*>(pixels), 4, dst));
    const uint8_t expected[16] = {
        0,   0,   0,   255,
        255, 255, 255, 255,
        255, 0,   0,   255,
        132, 130, 8,   255,
    };
    CHECK(std::memcmp(dst, expected, sizeof(expected)) == 0);
}

void test_packed16_and_a8_conversions() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    // A8_UNORM -> Rgba8Unorm
    {
        const auto spec = pcc::classify(D::A8_UNORM, F::Rgba8Unorm);
        CHECK(spec.active() && spec.src_bpp == 1u && spec.dst_bpp == 4u);
        const uint8_t src[3] = {0x00u, 0x7Fu, 0xFFu};
        uint8_t dst[12] = {};
        CHECK(pcc::convert_texels(spec.kind, src, 3, dst));
        const uint8_t expected[12] = {0, 0, 0, 0x00u, 0, 0, 0, 0x7Fu, 0, 0, 0, 0xFFu};
        CHECK(std::memcmp(dst, expected, sizeof(expected)) == 0);
    }

    // B5G5R5A1_UNORM -> Rgba8Unorm
    {
        const auto spec = pcc::classify(D::B5G5R5A1_UNORM, F::Rgba8Unorm);
        CHECK(spec.active() && spec.src_bpp == 2u && spec.dst_bpp == 4u);
        const uint16_t pixels[3] = {
            static_cast<uint16_t>((1u << 15) | (31u << 10) | (0u << 5) | 0u),  // opaque red
            static_cast<uint16_t>((0u << 15) | (0u << 10) | (31u << 5) | 31u), // transparent cyan
            static_cast<uint16_t>((1u << 15) | (15u << 10) | (16u << 5) | 1u), // R=123, G=132, B=8, A=255
        };
        uint8_t dst[12] = {};
        CHECK(pcc::convert_texels(spec.kind, reinterpret_cast<const uint8_t*>(pixels), 3, dst));
        const uint8_t expected[12] = {
            255, 0,   0,   255,
            0,   255, 255, 0,
            123, 132, 8,   255,
        };
        CHECK(std::memcmp(dst, expected, sizeof(expected)) == 0);
    }

    // B4G4R4A4_UNORM -> Rgba8Unorm
    {
        const auto spec = pcc::classify(D::B4G4R4A4_UNORM, F::Rgba8Unorm);
        CHECK(spec.active() && spec.src_bpp == 2u && spec.dst_bpp == 4u);
        const uint16_t pixels[2] = {
            0xF123u,  // A=0xF->0xFF, R=0x1->0x11, G=0x2->0x22, B=0x3->0x33
            0x0A5Cu,  // A=0x0->0x00, R=0xA->0xAA, G=0x5->0x55, B=0xC->0xCC
        };
        uint8_t dst[8] = {};
        CHECK(pcc::convert_texels(spec.kind, reinterpret_cast<const uint8_t*>(pixels), 2, dst));
        const uint8_t expected[8] = {0x11u, 0x22u, 0x33u, 0xFFu, 0xAAu, 0x55u, 0xCCu, 0x00u};
        CHECK(std::memcmp(dst, expected, sizeof(expected)) == 0);
    }
}

void test_r11g11b10_float_to_rgba16f() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    const auto spec = pcc::classify(D::R11G11B10_FLOAT, F::Rgba16Float);
    CHECK(spec.active() && spec.src_bpp == 4u && spec.dst_bpp == 8u);
    // Native Rg11b10Ufloat requires no conversion.
    CHECK(!pcc::classify(D::R11G11B10_FLOAT, F::Rg11b10Ufloat).active());

    auto pack = [](uint32_t r11, uint32_t g11, uint32_t b10) -> uint32_t {
        return (r11 & 0x7FFu) | ((g11 & 0x7FFu) << 11) | ((b10 & 0x3FFu) << 22);
    };
    const uint32_t pixels[4] = {
        // 0: (0.0, 1.0, 2.0) -> R=0 (0x0000), G=exp15 m=0 (0x3C00), B=exp16 m=0 (0x4000), A=1.0 (0x3C00)
        pack(0u, 15u << 6, 16u << 5),
        // 1: subnormals R=e0,m1 (2^-20 -> f16 0x0010), G=e0,m63 (0x03F0), B=e0,m1 (2^-19 -> f16 0x0020)
        pack(1u, 63u, 1u),
        // 2: max finite R=e30,m63 (0x7BF0 = 65024), G=e15,m32 (1.5 -> 0x3E00), B=e30,m31 (0x7BE0 = 64512)
        pack((30u << 6) | 63u, (15u << 6) | 32u, (30u << 5) | 31u),
        // 3: +Inf and NaN: R=+Inf (0x7C00), G=NaN (e31,m1 -> 0x7C10), B=+Inf (0x7C00)
        pack(31u << 6, (31u << 6) | 1u, 31u << 5),
    };
    uint8_t dst[32] = {};
    CHECK(pcc::convert_texels(spec.kind, reinterpret_cast<const uint8_t*>(pixels), 4, dst));

    // Pixel 0
    CHECK(read_u16(dst, 0) == 0x0000u);
    CHECK(read_u16(dst, 2) == 0x3C00u);
    CHECK(read_u16(dst, 4) == 0x4000u);
    CHECK(read_u16(dst, 6) == 0x3C00u);
    // Pixel 1 (exact subnormals)
    CHECK(read_u16(dst, 8) == 0x0010u);
    CHECK(read_u16(dst, 10) == 0x03F0u);
    CHECK(read_u16(dst, 12) == 0x0020u);
    CHECK(read_u16(dst, 14) == 0x3C00u);
    // Pixel 2 (max finite & 1.5)
    CHECK(read_u16(dst, 16) == 0x7BF0u);
    CHECK(read_u16(dst, 18) == 0x3E00u);
    CHECK(read_u16(dst, 20) == 0x7BE0u);
    CHECK(read_u16(dst, 22) == 0x3C00u);
    // Pixel 3 (+Inf & NaN)
    CHECK(read_u16(dst, 24) == 0x7C00u);
    CHECK(read_u16(dst, 26) == 0x7C10u);
    CHECK(read_u16(dst, 28) == 0x7C00u);
    CHECK(read_u16(dst, 30) == 0x3C00u);
}

void test_r9g9b9e5_sharedexp_to_rgba16f() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    const auto spec = pcc::classify(D::R9G9B9E5_SHAREDEXP, F::Rgba16Float);
    CHECK(spec.active() && spec.src_bpp == 4u && spec.dst_bpp == 8u);
    CHECK(!pcc::classify(D::R9G9B9E5_SHAREDEXP, F::Rgb9e5Ufloat).active());

    auto pack = [](uint32_t r9, uint32_t g9, uint32_t b9, uint32_t e5) -> uint32_t {
        return (r9 & 0x1FFu) | ((g9 & 0x1FFu) << 9) | ((b9 & 0x1FFu) << 18) | ((e5 & 0x1Fu) << 27);
    };
    const uint32_t pixels[3] = {
        // 0: exp=16 (bias15 -> 2^1), r=256 (1.0), g=128 (0.5), b=0 (0.0)
        pack(256u, 128u, 0u, 16u),
        // 1: exp=0 subnormals: r=1 (2^-24 -> 0x0001), g=511 (511*2^-24 -> 0x01FF), b=0
        pack(1u, 511u, 0u, 0u),
        // 2: max finite: exp=31, r=511 (65408 -> 0x7BFC), g=1 (2^7 = 128 -> 0x5800), b=256 (2^15 = 32768 -> 0x7800)
        pack(511u, 1u, 256u, 31u),
    };
    uint8_t dst[24] = {};
    CHECK(pcc::convert_texels(spec.kind, reinterpret_cast<const uint8_t*>(pixels), 3, dst));

    // Pixel 0: (1.0, 0.5, 0.0, 1.0)
    CHECK(read_u16(dst, 0) == 0x3C00u);
    CHECK(read_u16(dst, 2) == 0x3800u);
    CHECK(read_u16(dst, 4) == 0x0000u);
    CHECK(read_u16(dst, 6) == 0x3C00u);
    // Pixel 1: exact subnormals
    CHECK(read_u16(dst, 8) == 0x0001u);
    CHECK(read_u16(dst, 10) == 0x01FFu);
    CHECK(read_u16(dst, 12) == 0x0000u);
    CHECK(read_u16(dst, 14) == 0x3C00u);
    // Pixel 2: max finite 65408, 128, 32768
    CHECK(read_u16(dst, 16) == 0x7BFCu);
    CHECK(read_u16(dst, 18) == 0x5800u);
    CHECK(read_u16(dst, 20) == 0x7800u);
    CHECK(read_u16(dst, 22) == 0x3C00u);
}

void test_snorm8_xbox_hdr_and_norm16_conversions() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    // R8G8B8A8_SNORM -> Rgba16Float
    {
        const auto spec = pcc::classify(D::R8G8B8A8_SNORM, F::Rgba16Float);
        CHECK(spec.active() && spec.src_bpp == 4u && spec.dst_bpp == 8u);
        CHECK(!pcc::classify(D::R8G8B8A8_SNORM, F::Rgba8Snorm).active());
        const uint8_t src[8] = {
            0x00u,  // 0 -> +0.0 (0x0000)
            0x7Fu,  // +127 -> +1.0 (0x3C00)
            0x81u,  // -127 -> -1.0 (0xBC00)
            0x80u,  // -128 -> clamped -1.0 (0xBC00)
            0x40u,  // +64 -> 64/127 ~= 0.503937 -> 0x3808 (0.50390625)
            0xC0u,  // -64 -> -64/127 -> 0xB808
            0x01u,  // +1 -> 1/127 ~= 0.007874016 -> 0x2008
            0xFFu,  // -1 -> -1/127 -> 0xA008
        };
        uint8_t dst[16] = {};
        CHECK(pcc::convert_texels(spec.kind, src, 2, dst));
        CHECK(read_u16(dst, 0) == 0x0000u);
        CHECK(read_u16(dst, 2) == 0x3C00u);
        CHECK(read_u16(dst, 4) == 0xBC00u);
        CHECK(read_u16(dst, 6) == 0xBC00u);
        CHECK(read_u16(dst, 8) == 0x3808u);
        CHECK(read_u16(dst, 10) == 0xB808u);
        CHECK(read_u16(dst, 12) == 0x2008u);
        CHECK(read_u16(dst, 14) == 0xA008u);
    }

    // Xbox R10G10B10_7E3_A2_FLOAT & R10G10B10_6E4_A2_FLOAT -> Rgba16Float
    {
        const auto s7 = pcc::classify(D::R10G10B10_7E3_A2_FLOAT, F::Rgba16Float);
        const auto s6 = pcc::classify(D::R10G10B10_6E4_A2_FLOAT, F::Rgba16Float);
        CHECK(s7.active() && s6.active());
        // 7e3: e=3,m=0 => 1.0 (0x3C00); e=0,m=1 => 2^-9 (exp=6 => 0x1800); e=7,m=127 => 31.875 (0x4FF8); a2=2 => 2/3 (0x3955)
        const uint32_t px7 = (3u << 7) | (1u << 10) | (((7u << 7) | 127u) << 20) | (2u << 30);
        uint8_t dst7[8] = {};
        CHECK(pcc::convert_texels(s7.kind, reinterpret_cast<const uint8_t*>(&px7), 1, dst7));
        CHECK(read_u16(dst7, 0) == 0x3C00u);
        CHECK(read_u16(dst7, 2) == 0x1800u);
        CHECK(read_u16(dst7, 4) == 0x4FF8u);
        CHECK(read_u16(dst7, 6) == 0x3955u);

        // 6e4: e=7,m=0 => 1.0 (0x3C00); e=0,m=1 => 2^-12 (exp=3 => 0x0C00); e=15,m=63 => 508.0 (0x5FF0); a2=3 => 1.0 (0x3C00)
        const uint32_t px6 = (7u << 6) | (1u << 10) | (((15u << 6) | 63u) << 20) | (3u << 30);
        uint8_t dst6[8] = {};
        CHECK(pcc::convert_texels(s6.kind, reinterpret_cast<const uint8_t*>(&px6), 1, dst6));
        CHECK(read_u16(dst6, 0) == 0x3C00u);
        CHECK(read_u16(dst6, 2) == 0x0C00u);
        CHECK(read_u16(dst6, 4) == 0x5FF0u);
        CHECK(read_u16(dst6, 6) == 0x3C00u);
    }

    // Norm16: R16G16_UNORM -> Rg32Float and R16_SNORM -> R16Float
    {
        const auto s_rg = pcc::classify(D::R16G16_UNORM, F::Rg32Float);
        CHECK(s_rg.active() && s_rg.src_bpp == 4u && s_rg.dst_bpp == 8u);
        const uint16_t src_rg[2] = {0u, 65535u};
        uint8_t dst_rg[8] = {};
        CHECK(pcc::convert_texels(s_rg.kind, reinterpret_cast<const uint8_t*>(src_rg), 1, dst_rg));
        CHECK(read_f32(dst_rg, 0) == 0.0f);
        CHECK(read_f32(dst_rg, 4) == 1.0f);

        const auto s_r = pcc::classify(D::R16_SNORM, F::R16Float);
        CHECK(s_r.active() && s_r.src_bpp == 2u && s_r.dst_bpp == 2u);
        const int16_t src_r[2] = {-32768, 32767};
        uint8_t dst_r[4] = {};
        CHECK(pcc::convert_texels(s_r.kind, reinterpret_cast<const uint8_t*>(src_r), 2, dst_r));
        CHECK(read_u16(dst_r, 0) == 0xBC00u);
        CHECK(read_u16(dst_r, 2) == 0x3C00u);
    }

    // Multi-row + multi-slice convert_rows & bounds validation
    {
        // 2x2x2 B5G6R5_UNORM with src_pitch=16, slice_pitch=64
        std::vector<uint8_t> src(128, 0xAAu);
        const uint16_t red = static_cast<uint16_t>(31u << 11);
        const uint16_t green = static_cast<uint16_t>(63u << 5);
        std::memcpy(src.data() + 0, &red, 2);
        std::memcpy(src.data() + 2, &green, 2);
        std::memcpy(src.data() + 16, &green, 2);
        std::memcpy(src.data() + 18, &red, 2);
        std::memcpy(src.data() + 64, &green, 2);
        std::memcpy(src.data() + 66, &green, 2);
        std::memcpy(src.data() + 80, &red, 2);
        std::memcpy(src.data() + 82, &red, 2);

        std::vector<uint8_t> out(16, 0xEEu);  // pre-dirty scratch to verify zero padding
        uint32_t pitch = 0;
        CHECK(pcc::convert_rows(pcc::ConversionKind::B5G6R5UnormToRgba8Unorm, src.data(), src.size(), 2, 2, 2, 16, 64,
                                &out, &pitch));
        CHECK(pitch == 256u);
        CHECK(out.size() == 256u * 4u);
        // Slice 0 row 0: red, green
        CHECK(out[0] == 255 && out[1] == 0 && out[2] == 0 && out[3] == 255);
        CHECK(out[4] == 0 && out[5] == 255 && out[6] == 0 && out[7] == 255);
        // Padding zeroed
        CHECK(out[8] == 0 && out[255] == 0);
        // Slice 1 row 1 (index 3 * 256): red, red
        const size_t s1r1 = 3u * 256u;
        CHECK(out[s1r1 + 0] == 255 && out[s1r1 + 1] == 0 && out[s1r1 + 3] == 255);
        CHECK(out[s1r1 + 4] == 255 && out[s1r1 + 5] == 0 && out[s1r1 + 7] == 255);

        // Truncated source rejected cleanly
        CHECK(!pcc::convert_rows(pcc::ConversionKind::B5G6R5UnormToRgba8Unorm, src.data(), 60, 2, 2, 2, 16, 64, &out,
                                 &pitch));
    }

    // resolve_wgpu_format prefers created_format (e.g. sRGB + UAV stored as linear base)
    {
        CHECK(pcc::resolve_wgpu_format(static_cast<uint32_t>(D::R8G8B8A8_UNORM_SRGB),
                                       dg::ResourceFlags::AllowUnorderedAccess, F::Rgba8Unorm, 0u) == F::Rgba8Unorm);
        CHECK(pcc::resolve_wgpu_format(static_cast<uint32_t>(D::R11G11B10_FLOAT), dg::ResourceFlags::AllowRenderTarget,
                                       F::Undefined, 0u) == F::Rgba16Float);
        CHECK(pcc::resolve_wgpu_format(static_cast<uint32_t>(D::R11G11B10_FLOAT), 0u, F::Undefined, 0u) ==
              F::Rg11b10Ufloat);
    }
}

// =================================================================================================
// Part 2: End-to-end Guest D3D12 CommandList CopyTextureRegion & resource_wgpu_format tests
// =================================================================================================

constexpr uint64_t kVCall = 0x140010000ull;

struct VCallSpec {
    uint64_t target = 0;
    uint32_t slot = 0;
    std::vector<uint64_t> args;
};

thread_local VCallSpec t_spec;

void sub_vcall(GuestState* s) {
    static constexpr uint32_t kRegs[4] = {GuestReg::Rcx, GuestReg::Rdx, GuestReg::R8, GuestReg::R9};
    const size_t n = t_spec.args.size();
    const uint64_t extra = n > 4 ? (n - 4) * 8u : 0u;
    const uint64_t frame = ((0x20u + extra + 15u) & ~uint64_t{15u}) + 8u;
    s->gpr[GuestReg::Rsp] -= frame;
    const uint64_t rsp = s->gpr[GuestReg::Rsp];
    for (size_t i = 0; i < n; ++i) {
        if (i < 4) {
            s->gpr[kRegs[i]] = t_spec.args[i];
        } else {
            CHECK(com::write_guest(rsp + 0x20u + 8u * (i - 4u), t_spec.args[i]));
        }
    }
    uint64_t target = t_spec.target;
    if (target == 0) {
        uint64_t vtable = 0;
        CHECK(com::read_guest(s->gpr[GuestReg::Rcx], vtable));
        CHECK(com::read_guest(vtable + 8ull * t_spec.slot, target));
    }
    s->gpr[GuestReg::Rsp] -= 8u;
    CHECK(com::write_guest(s->gpr[GuestReg::Rsp], kVCall + 0x40u));
    __playgta6_indirect_call(s, target);
    CHECK(s->gpr[GuestReg::Rsp] == rsp);
    s->gpr[GuestReg::Rsp] += frame + 8u;
}

const LiftedFunctionEntry kFunctions[] = {{kVCall, sub_vcall}};

struct Harness {
    os::VirtualMemoryArena arena;
    GuestThread thread{};
    uint64_t scratch_base = 0;
    uint64_t scratch_cursor = 0;
    std::vector<uint8_t> captured;

    explicit Harness(uint32_t features = pso::WgpuFeature::TextureCompressionBc | pso::WgpuFeature::Bgra8UnormStorage)
        : arena(os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere) {
        reset_guest_runtime();
        com::reset_com_bridge();
        dx::reset_for_tests();
        dg::reset_sret_stats();
        com::set_guest_memory(&arena);
        CHECK(register_lifted_functions(kFunctions));
        CHECK(create_guest_thread(arena, 512 * 1024, thread));
        CHECK(dx::register_d3d12_xs_exports() == 3);
        scratch_base = arena.virtual_alloc(0, 256u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        scratch_cursor = scratch_base;
        CHECK(scratch_base != 0);
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.bridge.features = features;
        opts.sink = [this](const uint8_t* bytes, size_t size) {
            captured.insert(captured.end(), bytes, bytes + size);
        };
        dx::set_device_options(opts);
    }

    ~Harness() {
        com::reset_com_bridge();
        dx::reset_for_tests();
        destroy_guest_thread(arena, thread);
        com::set_guest_memory(nullptr);
        reset_guest_runtime();
    }

    uint64_t alloc_scratch(size_t bytes, size_t align = 16) {
        scratch_cursor = (scratch_cursor + align - 1u) & ~(align - 1u);
        const uint64_t va = scratch_cursor;
        scratch_cursor += bytes;
        return va;
    }

    template <typename T>
    uint64_t put(const T& v) {
        const uint64_t va = alloc_scratch(sizeof(T), alignof(T));
        CHECK(com::write_guest(va, v));
        return va;
    }

    uint64_t put_bytes(const void* data, size_t bytes) {
        const uint64_t va = alloc_scratch(bytes, 16);
        CHECK(com::write_guest(va, data, bytes));
        return va;
    }

    uint64_t dcall(uint64_t target, std::initializer_list<uint64_t> args) {
        t_spec = VCallSpec{};
        t_spec.target = target;
        t_spec.args.assign(args.begin(), args.end());
        return call_guest(arena, thread.state, kVCall);
    }

    uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = VCallSpec{};
        t_spec.slot = slot;
        t_spec.args.push_back(obj);
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return call_guest(arena, thread.state, kVCall);
    }

    uint64_t create_device() {
        uint8_t params[0x50] = {};
        const uint32_t version = 4;
        std::memcpy(params, &version, 4);
        const uint64_t out = put<uint64_t>(0);
        const uint64_t target = dx::export_address("D3D12XboxCreateDevice");
        CHECK(target != 0);
        CHECK(static_cast<int32_t>(
                  dcall(target, {0, put_bytes(params, sizeof(params)), put(dg::IID_ID3D12Device11), out})) == 0);
        uint64_t dev = 0;
        CHECK(com::read_guest(out, dev));
        return dev;
    }

    uint64_t create_queue(uint64_t dev) {
        dg::GuestCommandQueueDesc qd{};
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(vcall(dev, 8, {put(qd), put(dg::IID_ID3D12CommandQueue), out})) == 0);
        uint64_t q = 0;
        CHECK(com::read_guest(out, q));
        return q;
    }

    uint64_t create_allocator(uint64_t dev) {
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(vcall(dev, 9, {0, put(dg::IID_ID3D12CommandAllocator), out})) == 0);
        uint64_t a = 0;
        CHECK(com::read_guest(out, a));
        return a;
    }

    uint64_t create_list(uint64_t dev, uint64_t alloc) {
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(vcall(dev, 12, {0, 0, alloc, 0, put(dg::IID_ID3D12GraphicsCommandList), out})) == 0);
        uint64_t l = 0;
        CHECK(com::read_guest(out, l));
        CHECK(static_cast<int32_t>(vcall(l, 9)) == 0);
        return l;
    }

    uint64_t create_committed(uint64_t dev, uint32_t heap_type, const dg::GuestResourceDesc& desc,
                              uint32_t initial_state = 0x400) {
        dg::GuestHeapProperties hp{};
        hp.Type = heap_type;
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(
                  vcall(dev, 27, {put(hp), 0, put(desc), initial_state, 0, put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t r = 0;
        CHECK(com::read_guest(out, r));
        return r;
    }

    void execute(uint64_t queue, std::initializer_list<uint64_t> lists) {
        std::vector<uint64_t> arr(lists.begin(), lists.end());
        const uint64_t va = put_bytes(arr.data(), arr.size() * 8u);
        vcall(queue, 35 /* ExecuteCommandListsX */, {arr.size(), va, 0, 0});
    }

    void release(std::initializer_list<uint64_t> objs) {
        for (uint64_t o : objs) {
            if (o != 0) {
                vcall(o, 2);
            }
        }
    }
};

dg::Resource* host_resource(uint64_t va) {
    auto r = com::InterfaceArg<dg::IResourceHost>::resolve(va);
    return r ? static_cast<dg::Resource*>(r.get()) : nullptr;
}

dg::GuestResourceDesc buffer_desc(uint64_t bytes) {
    dg::GuestResourceDesc d{};
    d.Dimension = dg::ResourceDimension::Buffer;
    d.Width = bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleCount = 1;
    d.Layout = 1;  // ROW_MAJOR
    return d;
}

dg::GuestResourceDesc tex2d_desc(uint32_t w, uint32_t h, uint32_t format, uint32_t flags) {
    dg::GuestResourceDesc d{};
    d.Dimension = dg::ResourceDimension::Texture2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = format;
    d.SampleCount = 1;
    d.Flags = flags;
    return d;
}

void test_copy_texture_region_promoted_uploads_and_readback_guard() {
    // Rg11b10UfloatRenderable and TextureFormatsTier1 intentionally disabled so R11G11B10_FLOAT RT,
    // R9G9B9E5_SHAREDEXP RT, and R8G8B8A8_SNORM RT all promote to Rgba16Float (8 B/px).
    Harness h(/*features=*/pso::WgpuFeature::TextureCompressionBc);
    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    // 1. Promoted B5G6R5_UNORM (85) sampled texture (2x2) -> Rgba8Unorm (4 B/px)
    const uint64_t b565_tex = h.create_committed(dev, dg::HeapType::Default, tex2d_desc(2, 2, 85, 0));
    const uint32_t b565_id = host_resource(b565_tex)->id();
    const uint64_t b565_buf = h.create_committed(dev, dg::HeapType::Upload, buffer_desc(1024));
    {
        std::vector<uint8_t> raw(512, 0u);
        const uint16_t red = static_cast<uint16_t>(31u << 11);
        const uint16_t blue = 31u;
        std::memcpy(raw.data() + 0, &red, 2);
        std::memcpy(raw.data() + 2, &blue, 2);
        std::memcpy(raw.data() + 256, &blue, 2);
        std::memcpy(raw.data() + 258, &red, 2);
        CHECK(com::write_guest(host_resource(b565_buf)->cpu_address(), raw.data(), raw.size()));
    }

    // 2. Promoted AllowRenderTarget R11G11B10_FLOAT (26) texture (2x2) -> Rgba16Float (8 B/px)
    const uint64_t r11_rt = h.create_committed(
        dev, dg::HeapType::Default, tex2d_desc(2, 2, 26, dg::ResourceFlags::AllowRenderTarget));
    const uint32_t r11_id = host_resource(r11_rt)->id();
    const uint64_t r11_buf = h.create_committed(dev, dg::HeapType::Upload, buffer_desc(1024));
    {
        std::vector<uint8_t> raw(512, 0u);
        // R=1.0 (e=15,m=0), G=2.0 (e=16,m=0), B=0.5 (e=14,m=0)
        const uint32_t px0 = (15u << 6) | ((16u << 6) << 11) | ((14u << 5) << 22);
        // R=0.0, G=1.0, B=1.0
        const uint32_t px1 = (0u) | ((15u << 6) << 11) | ((15u << 5) << 22);
        std::memcpy(raw.data() + 0, &px0, 4);
        std::memcpy(raw.data() + 4, &px1, 4);
        std::memcpy(raw.data() + 256, &px1, 4);
        std::memcpy(raw.data() + 260, &px0, 4);
        CHECK(com::write_guest(host_resource(r11_buf)->cpu_address(), raw.data(), raw.size()));
    }

    // 3. Promoted AllowRenderTarget R8G8B8A8_SNORM (31) texture (2x1) -> Rgba16Float (8 B/px)
    const uint64_t snorm_rt = h.create_committed(
        dev, dg::HeapType::Default, tex2d_desc(2, 1, 31, dg::ResourceFlags::AllowRenderTarget));
    const uint32_t snorm_id = host_resource(snorm_rt)->id();
    const uint64_t snorm_buf = h.create_committed(dev, dg::HeapType::Upload, buffer_desc(512));
    {
        const uint8_t raw[8] = {0x7Fu, 0x80u, 0x00u, 0x81u, 0x00u, 0x7Fu, 0x80u, 0x7Fu};
        CHECK(com::write_guest(host_resource(snorm_buf)->cpu_address(), raw, sizeof(raw)));
    }

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    const size_t mark = h.captured.size();

    auto record_upload = [&](uint64_t dst_tex, uint64_t src_buf, uint32_t fmt, uint32_t w, uint32_t h_px,
                             uint32_t row_pitch) {
        dg::GuestTextureCopyLocation dst_loc{};
        dst_loc.pResource = dst_tex;
        dst_loc.Type = 0;  // SUBRESOURCE_INDEX
        dst_loc.PlacedFootprint.Offset = 0;

        dg::GuestTextureCopyLocation src_loc{};
        src_loc.pResource = src_buf;
        src_loc.Type = 1;  // PLACED_FOOTPRINT
        src_loc.PlacedFootprint.Offset = 0;
        src_loc.PlacedFootprint.Footprint.Format = fmt;
        src_loc.PlacedFootprint.Footprint.Width = w;
        src_loc.PlacedFootprint.Footprint.Height = h_px;
        src_loc.PlacedFootprint.Footprint.Depth = 1;
        src_loc.PlacedFootprint.Footprint.RowPitch = row_pitch;

        h.vcall(list, 16 /* CopyTextureRegion */, {h.put(dst_loc), 0, 0, 0, h.put(src_loc), 0});
    };

    record_upload(b565_tex, b565_buf, 85, 2, 2, 256);
    record_upload(r11_rt, r11_buf, 26, 2, 2, 256);
    record_upload(snorm_rt, snorm_buf, 31, 2, 1, 256);

    // Also verify inverted depth viewport does not fail/crash and clamps safely.
    pso::D3D12Viewport inv_vp{0.0f, 0.0f, 64.0f, 64.0f, 1.0f, 0.0f};
    h.vcall(list, 21 /* RSSetViewports */, {1, h.put(inv_vp)});

    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});

    // Zero copies skipped!
    CHECK(hdev->stats().unsupported_copies == 0);

    const auto ps = parse_packets(h.captured, mark);
    bool saw_b565_create = false;
    bool saw_b565_write = false;
    bool saw_r11_create = false;
    bool saw_r11_write = false;
    bool saw_snorm_write = false;

    for (const Packet& p : ps) {
        if (p.opcode == GpuOpcode::CreateTexture2) {
            const auto ct = payload_as<GpuCreateTexture2Payload>(p);
            if (ct.id == b565_id) {
                CHECK(ct.format == static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm));
                saw_b565_create = true;
            } else if (ct.id == r11_id) {
                CHECK(ct.format == static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba16Float));
                saw_r11_create = true;
            }
        } else if (p.opcode == GpuOpcode::WriteTexture) {
            const auto wt = payload_as<GpuWriteTexturePayload>(p);
            const uint8_t* data = p.payload.data() + sizeof(GpuWriteTexturePayload);
            if (wt.texture_id == b565_id) {
                CHECK(wt.width == 2u && wt.height == 2u && wt.depth_or_layers == 1u);
                CHECK(wt.bytes_per_row == 256u);
                CHECK(wt.data_len == 512u);
                CHECK(p.payload.size() >= sizeof(GpuWriteTexturePayload) + 512u);
                // Row 0: red (255,0,0,255), blue (0,0,255,255)
                CHECK(data[0] == 255 && data[1] == 0 && data[2] == 0 && data[3] == 255);
                CHECK(data[4] == 0 && data[5] == 0 && data[6] == 255 && data[7] == 255);
                // Row 1: blue, red
                CHECK(data[256] == 0 && data[257] == 0 && data[258] == 255 && data[259] == 255);
                CHECK(data[260] == 255 && data[261] == 0 && data[262] == 0 && data[263] == 255);
                saw_b565_write = true;
            } else if (wt.texture_id == r11_id) {
                CHECK(wt.width == 2u && wt.height == 2u && wt.depth_or_layers == 1u);
                CHECK(wt.bytes_per_row == 256u);
                CHECK(wt.data_len == 512u);
                CHECK(p.payload.size() >= sizeof(GpuWriteTexturePayload) + 512u);
                // Row 0 pixel 0: 8 B/px Rgba16Float (1.0=0x3C00, 2.0=0x4000, 0.5=0x3800, 1.0=0x3C00)
                CHECK(read_u16(data, 0) == 0x3C00u);
                CHECK(read_u16(data, 2) == 0x4000u);
                CHECK(read_u16(data, 4) == 0x3800u);
                CHECK(read_u16(data, 6) == 0x3C00u);
                // Row 0 pixel 1: (0.0=0x0000, 1.0=0x3C00, 1.0=0x3C00, 1.0=0x3C00)
                CHECK(read_u16(data, 8) == 0x0000u);
                CHECK(read_u16(data, 10) == 0x3C00u);
                CHECK(read_u16(data, 12) == 0x3C00u);
                CHECK(read_u16(data, 14) == 0x3C00u);
                // Row 1 pixel 0: px1
                CHECK(read_u16(data, 256) == 0x0000u);
                CHECK(read_u16(data, 258) == 0x3C00u);
                CHECK(read_u16(data, 260) == 0x3C00u);
                CHECK(read_u16(data, 262) == 0x3C00u);
                saw_r11_write = true;
            } else if (wt.texture_id == snorm_id) {
                CHECK(wt.bytes_per_row == 256u && wt.data_len == 256u);
                CHECK(read_u16(data, 0) == 0x3C00u);   // +127 -> +1.0
                CHECK(read_u16(data, 2) == 0xBC00u);   // -128 -> -1.0
                CHECK(read_u16(data, 4) == 0x0000u);   // 0 -> 0.0
                CHECK(read_u16(data, 6) == 0xBC00u);   // -127 -> -1.0
                saw_snorm_write = true;
            }
        }
    }
    CHECK(saw_b565_create && saw_b565_write);
    CHECK(saw_r11_create && saw_r11_write);
    CHECK(saw_snorm_write);

    // 4. Readback guard: CopyTextureRegion from promoted AllowRenderTarget R11G11B10_FLOAT -> READBACK
    // buffer must be skipped (never emit 4 B/px readback against an 8 B/px Rgba16Float GPU texture!).
    const uint64_t rb_buf = h.create_committed(dev, dg::HeapType::Readback, buffer_desc(1024));
    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    const size_t rb_mark = h.captured.size();
    {
        dg::GuestTextureCopyLocation dst_loc{};
        dst_loc.pResource = rb_buf;
        dst_loc.Type = 1;
        dst_loc.PlacedFootprint.Offset = 0;
        dst_loc.PlacedFootprint.Footprint.Format = 26;
        dst_loc.PlacedFootprint.Footprint.Width = 2;
        dst_loc.PlacedFootprint.Footprint.Height = 2;
        dst_loc.PlacedFootprint.Footprint.Depth = 1;
        dst_loc.PlacedFootprint.Footprint.RowPitch = 256;

        dg::GuestTextureCopyLocation src_loc{};
        src_loc.pResource = r11_rt;
        src_loc.Type = 0;
        src_loc.PlacedFootprint.Offset = 0;

        h.vcall(list, 16 /* CopyTextureRegion */, {h.put(dst_loc), 0, 0, 0, h.put(src_loc), 0});
    }
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});
    CHECK(hdev->stats().unsupported_copies == 1);
    for (const Packet& p : parse_packets(h.captured, rb_mark)) {
        CHECK(p.opcode != GpuOpcode::ReadbackTexture);
    }

    // 5. resource_wgpu_format honors TextureInfo::created_format for sRGB + UAV textures:
    // CopyResource from RGBA8_UNORM_SRGB+UAV (created as linear Rgba8Unorm) -> RGBA8_UNORM succeeds.
    const uint64_t srgb_uav = h.create_committed(
        dev, dg::HeapType::Default, tex2d_desc(16, 16, 29, dg::ResourceFlags::AllowUnorderedAccess));
    const uint64_t lin_dst = h.create_committed(
        dev, dg::HeapType::Default, tex2d_desc(16, 16, 28, dg::ResourceFlags::AllowUnorderedAccess));
    const uint64_t skips_before = hdev->stats().unsupported_copies;
    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    h.vcall(list, 17 /* CopyResource */, {lin_dst, srgb_uav});
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});
    CHECK(hdev->stats().unsupported_copies == skips_before);

    h.release({list, alloc, q, b565_tex, b565_buf, r11_rt, r11_buf, snorm_rt, snorm_buf, rb_buf, srgb_uav, lin_dst, dev});
}

}  // namespace

int main() {
    test_b5g6r5_mapping_and_conversion();
    test_packed16_and_a8_conversions();
    test_r11g11b10_float_to_rgba16f();
    test_r9g9b9e5_sharedexp_to_rgba16f();
    test_snorm8_xbox_hdr_and_norm16_conversions();
    test_copy_texture_region_promoted_uploads_and_readback_guard();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_promoted_format_copies\n");
    return 0;
}
