#pragma once

// Xbox-accurate PresentX color-space classification, HDR10 PQ / scRGB BT.2390 EETF tonemapping,
// luminance-preserving Rec.2020 -> Rec.709 gamut compression, and WGSL fragment shader generation.
//
// Extracted from d3d12_xs_xbox.cpp so the colorimetry math, CPU reference evaluators, classifier,
// and WGSL emitter stay in a single self-contained, directly testable module.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

#include "gpu/d3d12_xs_xbox.h"
#include "gpu/pso_cache.h"

namespace playgta6::gpu::d3d12_guest::xbox::presentx_color {

// ---------------------------------------------------------------------------------------------
// Colorimetry constants (ITU-R BT.2408 / BT.2390 / SMPTE ST.2084 / Xbox scRGB)
// ---------------------------------------------------------------------------------------------

inline constexpr float kHdrPaperWhiteNits = 203.0f;       // ITU-R BT.2408 SDR reference white (cd/m^2)
inline constexpr float kHdrMasteringPeakNits = 4000.0f;   // ITU-R BT.2390 console HDR10/scRGB mastering peak
inline constexpr float kScRgbReferenceWhiteNits = 80.0f;  // Xbox / Windows DXGI scRGB FP16: 1.0 == 80 nits
inline constexpr float kScRgbToPaperWhiteScale = kScRgbReferenceWhiteNits / kHdrPaperWhiteNits;  // 80 / 203
inline constexpr float kPqPeakNits = 10000.0f;

// SMPTE ST.2084 PQ exact dyadic rationals.
inline constexpr float kPqM1 = 0.1593017578125f;   // 2610 / 16384
inline constexpr float kPqM2 = 78.84375f;          // 2523 / 32
inline constexpr float kPqC1 = 0.8359375f;         // 3424 / 4096
inline constexpr float kPqC2 = 18.8515625f;        // 2413 / 128
inline constexpr float kPqC3 = 18.6875f;           // 2392 / 128

// Precomputed ST.2084 PQ endpoints for ITU-R BT.2390 EETF (Lw = 4000 nits, Ldst = 203 nits):
//   PQ(203 nits)  = 0.58068888
//   PQ(4000 nits) = 0.90257239
//   maxLum        = PQ(203) / PQ(4000) = 0.64337096
//   KS            = 1.5 * maxLum - 0.5 = 0.46505644 (~40.2 nits, exact 1:1 below knee)
inline constexpr float kBt2390PqPaperWhite = 0.58068888f;
inline constexpr float kBt2390PqMasteringPeak = 0.90257239f;
inline constexpr float kBt2390MaxLum = kBt2390PqPaperWhite / kBt2390PqMasteringPeak;
inline constexpr float kBt2390KneeStart = 1.5f * kBt2390MaxLum - 0.5f;

// ITU-R BT.709 luminance weights (D65).
inline constexpr float kRec709LumaR = 0.2126f;
inline constexpr float kRec709LumaG = 0.7152f;
inline constexpr float kRec709LumaB = 0.0722f;

// ---------------------------------------------------------------------------------------------
// CPU reference math (mirrors the generated WGSL line-for-line in IEEE 754 float32)
// ---------------------------------------------------------------------------------------------

struct Rgb3 {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

inline float rec709_luminance(Rgb3 c) {
    return kRec709LumaR * c.r + kRec709LumaG * c.g + kRec709LumaB * c.b;
}

inline float linear_nits_to_pq(float nits) {
    if (!(nits > 0.0f)) {
        return 0.0f;
    }
    const float y = std::min(nits / kPqPeakNits, 1.0f);
    const float ym = std::pow(y, kPqM1);
    const float num = kPqC1 + kPqC2 * ym;
    const float den = 1.0f + kPqC3 * ym;
    return std::pow(std::max(num / den, 0.0f), kPqM2);
}

inline float pq_to_linear_nits(float pq) {
    const float c = std::clamp(pq, 0.0f, 1.0f);
    const float n = std::pow(std::max(c, 1e-7f), 1.0f / kPqM2);
    const float num = std::max(n - kPqC1, 0.0f);
    const float den = std::max(kPqC2 - kPqC3 * n, 1e-6f);
    return std::pow(num / den, 1.0f / kPqM1) * kPqPeakNits;
}

inline Rgb3 pq_to_linear_sdr(Rgb3 pq) {
    constexpr float kScale = 1.0f / kHdrPaperWhiteNits;
    return {
        pq_to_linear_nits(pq.r) * kScale,
        pq_to_linear_nits(pq.g) * kScale,
        pq_to_linear_nits(pq.b) * kScale,
    };
}

inline Rgb3 gamut_compress_rec709(Rgb3 rgb) {
    const float y = rec709_luminance(rgb);
    if (y <= 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }
    const float min_c = std::min({rgb.r, rgb.g, rgb.b});
    if (min_c < 0.0f) {
        const float t = y / (y - min_c);
        return {
            std::max(y + t * (rgb.r - y), 0.0f),
            std::max(y + t * (rgb.g - y), 0.0f),
            std::max(y + t * (rgb.b - y), 0.0f),
        };
    }
    return rgb;
}

inline Rgb3 rec2020_to_rec709(Rgb3 rgb) {
    const Rgb3 raw{
        1.6604910f * rgb.r - 0.5876411f * rgb.g - 0.0728499f * rgb.b,
        -0.1245505f * rgb.r + 1.1328999f * rgb.g - 0.0083494f * rgb.b,
        -0.0181508f * rgb.r - 0.1005789f * rgb.g + 1.1187297f * rgb.b,
    };
    return gamut_compress_rec709(raw);
}

// ITU-R BT.2390-11 EETF applied to maxRGB in paper-white-normalized linear space (1.0 == 203 nits),
// preserving exact hue ratios (r:g:b) and exact 1:1 passthrough below the knee while compressing
// highlights smoothly from 203 nits through 4000 nits without blowing out at ~284 nits.
inline Rgb3 tonemap_bt2390_eetf(Rgb3 lin) {
    const Rgb3 c{std::max(lin.r, 0.0f), std::max(lin.g, 0.0f), std::max(lin.b, 0.0f)};
    const float peak = std::max({c.r, c.g, c.b});
    if (peak <= 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }
    const float e1 = std::min(linear_nits_to_pq(peak * kHdrPaperWhiteNits) / kBt2390PqMasteringPeak, 1.0f);
    if (e1 <= kBt2390KneeStart) {
        return c;
    }
    float mapped = 1.0f;
    if (e1 < 1.0f) {
        const float t = (e1 - kBt2390KneeStart) / (1.0f - kBt2390KneeStart);
        const float t2 = t * t;
        const float t3 = t2 * t;
        const float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
        const float h10 = t3 - 2.0f * t2 + t;
        const float h01 = -2.0f * t3 + 3.0f * t2;
        const float e2 = h00 * kBt2390KneeStart + h10 * (1.0f - kBt2390KneeStart) + h01 * kBt2390MaxLum;
        mapped = std::clamp(pq_to_linear_nits(e2 * kBt2390PqMasteringPeak) / kHdrPaperWhiteNits, 0.0f, 1.0f);
    }
    const float scale = mapped / peak;
    return {c.r * scale, c.g * scale, c.b * scale};
}

inline float linear_to_srgb_scalar(float lin) {
    const float c = std::clamp(lin, 0.0f, 1.0f);
    if (c >= 1.0f) {
        return 1.0f;
    }
    if (c <= 0.0031308f) {
        return c * 12.92f;
    }
    return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

inline Rgb3 linear_to_srgb(Rgb3 lin) {
    return {
        linear_to_srgb_scalar(lin.r),
        linear_to_srgb_scalar(lin.g),
        linear_to_srgb_scalar(lin.b),
    };
}

inline float srgb_to_linear_scalar(float s) {
    const float c = std::clamp(s, 0.0f, 1.0f);
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline Rgb3 srgb_to_linear(Rgb3 s) {
    return {
        srgb_to_linear_scalar(s.r),
        srgb_to_linear_scalar(s.g),
        srgb_to_linear_scalar(s.b),
    };
}

inline Rgb3 convert_present_rgb(PresentTransferMode mode, Rgb3 rgb) {
    using TM = PresentTransferMode;
    switch (mode) {
    case TM::PassthroughSrgb:
        return rgb;
    case TM::LinearSdrToSrgb:
        return linear_to_srgb(rgb);
    case TM::LinearHdrToSrgb: {
        const Rgb3 scaled{
            rgb.r * kScRgbToPaperWhiteScale,
            rgb.g * kScRgbToPaperWhiteScale,
            rgb.b * kScRgbToPaperWhiteScale,
        };
        return linear_to_srgb(tonemap_bt2390_eetf(gamut_compress_rec709(scaled)));
    }
    case TM::Hdr10PqToSrgb:
        return linear_to_srgb(tonemap_bt2390_eetf(rec2020_to_rec709(pq_to_linear_sdr(rgb))));
    case TM::Hdr10StudioPqToSrgb: {
        const Rgb3 full{
            std::clamp((rgb.r - (64.0f / 1023.0f)) * (1023.0f / 876.0f), 0.0f, 1.0f),
            std::clamp((rgb.g - (64.0f / 1023.0f)) * (1023.0f / 876.0f), 0.0f, 1.0f),
            std::clamp((rgb.b - (64.0f / 1023.0f)) * (1023.0f / 876.0f), 0.0f, 1.0f),
        };
        return linear_to_srgb(tonemap_bt2390_eetf(rec2020_to_rec709(pq_to_linear_sdr(full))));
    }
    case TM::StudioSdrToSrgb:
        return {
            std::clamp((rgb.r - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f),
            std::clamp((rgb.g - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f),
            std::clamp((rgb.b - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f),
        };
    case TM::Rec2020G22ToSrgb:
        return linear_to_srgb(rec2020_to_rec709(srgb_to_linear(rgb)));
    case TM::Rec2020StudioG22ToSrgb: {
        const Rgb3 full{
            std::clamp((rgb.r - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f),
            std::clamp((rgb.g - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f),
            std::clamp((rgb.b - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f),
        };
        return linear_to_srgb(rec2020_to_rec709(srgb_to_linear(full)));
    }
    default:
        return rgb;
    }
}

// ---------------------------------------------------------------------------------------------
// PresentX plane color classifier
// ---------------------------------------------------------------------------------------------

inline PresentPlaneColorPlan classify_present_plane_color_impl(uint32_t dxgi_format, uint32_t raw_color_space,
                                                               bool has_sub_rect, bool is_overlay_plane) {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    using CS = PresentColorSpace;
    using TM = PresentTransferMode;

    PresentPlaneColorPlan plan{};
    const auto d = static_cast<D>(dxgi_format);
    bool is_float_hdr = false;
    bool is_hdr10_capable = false;
    bool is_srgb_resource = false;
    bool format_opaque_alpha = false;

    switch (d) {
    case D::R8G8B8A8_UNORM:
    case D::R8G8B8A8_TYPELESS:
        plan.canvas_format = static_cast<uint8_t>(F::Rgba8Unorm);
        break;
    case D::R8G8B8A8_UNORM_SRGB:
        plan.canvas_format = static_cast<uint8_t>(F::Rgba8Unorm);
        plan.sample_view_format = static_cast<uint8_t>(F::Rgba8Unorm);
        is_srgb_resource = true;
        break;
    case D::B8G8R8A8_UNORM:
    case D::B8G8R8A8_TYPELESS:
        plan.canvas_format = static_cast<uint8_t>(F::Bgra8Unorm);
        break;
    case D::B8G8R8A8_UNORM_SRGB:
        plan.canvas_format = static_cast<uint8_t>(F::Bgra8Unorm);
        plan.sample_view_format = static_cast<uint8_t>(F::Bgra8Unorm);
        is_srgb_resource = true;
        break;
    case D::B8G8R8X8_UNORM:
    case D::B8G8R8X8_TYPELESS:
        plan.canvas_format = static_cast<uint8_t>(F::Bgra8Unorm);
        format_opaque_alpha = true;
        break;
    case D::B8G8R8X8_UNORM_SRGB:
        plan.canvas_format = static_cast<uint8_t>(F::Bgra8Unorm);
        plan.sample_view_format = static_cast<uint8_t>(F::Bgra8Unorm);
        format_opaque_alpha = true;
        is_srgb_resource = true;
        break;
    case D::R10G10B10A2_UNORM:
    case D::R10G10B10A2_TYPELESS:
        plan.canvas_format = static_cast<uint8_t>(F::Rgba8Unorm);
        is_hdr10_capable = true;
        break;
    case D::R16G16B16A16_FLOAT:
    case D::R16G16B16A16_TYPELESS:
    case D::R11G11B10_FLOAT:
        plan.canvas_format = static_cast<uint8_t>(F::Rgba8Unorm);
        is_float_hdr = true;
        is_hdr10_capable = true;
        break;
    default:
        return plan;
    }

    bool non_default_cs = false;
    switch (static_cast<CS>(raw_color_space)) {
    case CS::RgbFullG22NoneP709:
        plan.transfer = is_float_hdr ? TM::LinearHdrToSrgb : TM::PassthroughSrgb;
        break;
    case CS::RgbFullG10NoneP709:
        if (is_float_hdr) {
            plan.transfer = TM::LinearHdrToSrgb;
        } else if (is_srgb_resource) {
            // *_UNORM_SRGB surfaces already hold sRGB-encoded bytes (RTV writes hardware-encode
            // linear -> sRGB). Because sample_view_format selects the linear sibling (disabling
            // hardware sRGB decode on sample), pass the raw sRGB bytes through directly instead
            // of applying LinearSdrToSrgb (which would double-gamma-encode the image).
            plan.transfer = TM::PassthroughSrgb;
        } else {
            plan.transfer = TM::LinearSdrToSrgb;
        }
        non_default_cs = true;
        break;
    case CS::RgbStudioG22NoneP709:
        plan.transfer = is_float_hdr ? TM::LinearHdrToSrgb : TM::StudioSdrToSrgb;
        non_default_cs = true;
        break;
    case CS::RgbStudioG22NoneP2020:
        plan.transfer = TM::Rec2020StudioG22ToSrgb;
        non_default_cs = true;
        break;
    case CS::RgbFullG2084NoneP2020:
        if (is_hdr10_capable) {
            plan.transfer = TM::Hdr10PqToSrgb;
            non_default_cs = true;
        } else {
            plan.transfer = TM::PassthroughSrgb;
        }
        break;
    case CS::RgbStudioG2084NoneP2020:
        if (is_hdr10_capable) {
            plan.transfer = TM::Hdr10StudioPqToSrgb;
            non_default_cs = true;
        } else {
            plan.transfer = TM::StudioSdrToSrgb;
            non_default_cs = true;
        }
        break;
    case CS::RgbFullG22NoneP2020:
        plan.transfer = TM::Rec2020G22ToSrgb;
        non_default_cs = true;
        break;
    default:
        // Defensive fallback for unknown/unverified ColorSpace words: infer solely from format.
        plan.transfer = is_float_hdr ? TM::LinearHdrToSrgb : TM::PassthroughSrgb;
        break;
    }

    // Bottom-most base planes (!is_overlay_plane) are always composited opaque onto the swapchain
    // canvas: 3D scene/post-process targets in RGBA16F / R10G10B10A2 / RGBA8 commonly leave
    // alpha == 0.0, which would otherwise black out the screen in non-passthrough transfer shaders.
    plan.opaque_alpha = format_opaque_alpha || !is_overlay_plane;
    plan.needs_color_compositor =
        is_srgb_resource || is_float_hdr || non_default_cs || has_sub_rect || (format_opaque_alpha && is_overlay_plane);
    return plan;
}

// ---------------------------------------------------------------------------------------------
// PresentX WGSL shader sources
// ---------------------------------------------------------------------------------------------

inline constexpr std::string_view kColorPresentVs = R"(struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  var o: VsOut;
  o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  o.uv = vec2<f32>(x, y);
  return o;
}
)";

inline constexpr std::string_view kColorPresentRectVs = R"(struct RectUniform {
  uv_rect: vec4<f32>,
};
@group(0) @binding(2) var<uniform> u_rect: RectUniform;
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  var o: VsOut;
  o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  o.uv = u_rect.uv_rect.xy + vec2<f32>(x, y) * u_rect.uv_rect.zw;
  return o;
}
)";

inline std::string build_color_present_fs_wgsl(PresentTransferMode mode, bool opaque_alpha) {
    using TM = PresentTransferMode;
    std::string wgsl =
        "@group(0) @binding(0) var src: texture_2d<f32>;\n"
        "@group(0) @binding(1) var smp: sampler;\n";
    if (mode == TM::PassthroughSrgb) {
        if (opaque_alpha) {
            wgsl +=
                "@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n"
                "  let c = textureSampleLevel(src, smp, uv, 0.0);\n"
                "  return vec4<f32>(c.rgb, 1.0);\n"
                "}\n";
        } else {
            wgsl +=
                "@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n"
                "  return textureSampleLevel(src, smp, uv, 0.0);\n"
                "}\n";
        }
        return wgsl;
    }

    wgsl +=
        "fn linear_to_srgb(lin: vec3<f32>) -> vec3<f32> {\n"
        "  let c = clamp(lin, vec3<f32>(0.0), vec3<f32>(1.0));\n"
        "  let lo = c * 12.92;\n"
        "  let hi = 1.055 * pow(max(c, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);\n"
        "  let s = select(hi, lo, c <= vec3<f32>(0.0031308));\n"
        "  return select(s, vec3<f32>(1.0), c >= vec3<f32>(1.0));\n"
        "}\n";

    if (mode == TM::Rec2020G22ToSrgb || mode == TM::Rec2020StudioG22ToSrgb) {
        wgsl +=
            "fn srgb_to_linear(s: vec3<f32>) -> vec3<f32> {\n"
            "  let c = clamp(s, vec3<f32>(0.0), vec3<f32>(1.0));\n"
            "  let lo = c / 12.92;\n"
            "  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));\n"
            "  return select(hi, lo, c <= vec3<f32>(0.04045));\n"
            "}\n";
    }
    if (mode == TM::LinearHdrToSrgb || mode == TM::Hdr10PqToSrgb || mode == TM::Hdr10StudioPqToSrgb ||
        mode == TM::Rec2020G22ToSrgb || mode == TM::Rec2020StudioG22ToSrgb) {
        wgsl +=
            "fn gamut_compress_rec709(rgb: vec3<f32>) -> vec3<f32> {\n"
            "  let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));\n"
            "  if (y <= 0.0) {\n"
            "    return vec3<f32>(0.0);\n"
            "  }\n"
            "  let min_c = min(rgb.r, min(rgb.g, rgb.b));\n"
            "  if (min_c < 0.0) {\n"
            "    let t = y / (y - min_c);\n"
            "    return max(vec3<f32>(y) + t * (rgb - vec3<f32>(y)), vec3<f32>(0.0));\n"
            "  }\n"
            "  return rgb;\n"
            "}\n";
    }
    if (mode == TM::LinearHdrToSrgb || mode == TM::Hdr10PqToSrgb || mode == TM::Hdr10StudioPqToSrgb) {
        wgsl +=
            "fn linear_nits_to_pq(nits: f32) -> f32 {\n"
            "  if (nits <= 0.0) {\n"
            "    return 0.0;\n"
            "  }\n"
            "  let y = min(nits / 10000.0, 1.0);\n"
            "  let ym = pow(y, 0.1593017578125);\n"
            "  let num = 0.8359375 + 18.8515625 * ym;\n"
            "  let den = 1.0 + 18.6875 * ym;\n"
            "  return pow(max(num / den, 0.0), 78.84375);\n"
            "}\n"
            "fn pq_to_linear_nits_scalar(pq: f32) -> f32 {\n"
            "  let c = clamp(pq, 0.0, 1.0);\n"
            "  let n = pow(max(c, 1e-7), 1.0 / 78.84375);\n"
            "  let num = max(n - 0.8359375, 0.0);\n"
            "  let den = max(18.8515625 - 18.6875 * n, 1e-6);\n"
            "  return pow(num / den, 1.0 / 0.1593017578125) * 10000.0;\n"
            "}\n"
            "fn tonemap_bt2390_eetf(lin: vec3<f32>) -> vec3<f32> {\n"
            "  let c = max(lin, vec3<f32>(0.0));\n"
            "  let peak = max(c.r, max(c.g, c.b));\n"
            "  if (peak <= 0.0) {\n"
            "    return vec3<f32>(0.0);\n"
            "  }\n"
            "  let k_paper_white = 203.0;\n"
            "  let k_pq_paper = 0.58068888;\n"
            "  let k_pq_peak = 0.90257239;\n"
            "  let k_max_lum = k_pq_paper / k_pq_peak;\n"
            "  let k_ks = 1.5 * k_max_lum - 0.5;\n"
            "  let e1 = min(linear_nits_to_pq(peak * k_paper_white) / k_pq_peak, 1.0);\n"
            "  if (e1 <= k_ks) {\n"
            "    return c;\n"
            "  }\n"
            "  var mapped = 1.0;\n"
            "  if (e1 < 1.0) {\n"
            "    let t = (e1 - k_ks) / (1.0 - k_ks);\n"
            "    let t2 = t * t;\n"
            "    let t3 = t2 * t;\n"
            "    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;\n"
            "    let h10 = t3 - 2.0 * t2 + t;\n"
            "    let h01 = -2.0 * t3 + 3.0 * t2;\n"
            "    let e2 = h00 * k_ks + h10 * (1.0 - k_ks) + h01 * k_max_lum;\n"
            "    mapped = clamp(pq_to_linear_nits_scalar(e2 * k_pq_peak) / k_paper_white, 0.0, 1.0);\n"
            "  }\n"
            "  return c * (mapped / peak);\n"
            "}\n"
            "fn tonemap_soft_knee(lin: vec3<f32>) -> vec3<f32> {\n"
            "  return tonemap_bt2390_eetf(lin);\n"
            "}\n";
    }
    if (mode == TM::Hdr10PqToSrgb || mode == TM::Hdr10StudioPqToSrgb) {
        wgsl +=
            "fn pq_to_linear_sdr(pq: vec3<f32>) -> vec3<f32> {\n"
            "  let c = clamp(pq, vec3<f32>(0.0), vec3<f32>(1.0));\n"
            "  let m1 = 0.1593017578125;\n"
            "  let m2 = 78.84375;\n"
            "  let c1 = 0.8359375;\n"
            "  let c2 = 18.8515625;\n"
            "  let c3 = 18.6875;\n"
            "  let n = pow(max(c, vec3<f32>(1e-7)), vec3<f32>(1.0 / m2));\n"
            "  let num = max(n - vec3<f32>(c1), vec3<f32>(0.0));\n"
            "  let den = max(vec3<f32>(c2) - vec3<f32>(c3) * n, vec3<f32>(1e-6));\n"
            "  return pow(num / den, vec3<f32>(1.0 / m1)) * (10000.0 / 203.0);\n"
            "}\n";
    }
    if (mode == TM::Hdr10PqToSrgb || mode == TM::Hdr10StudioPqToSrgb || mode == TM::Rec2020G22ToSrgb ||
        mode == TM::Rec2020StudioG22ToSrgb) {
        wgsl +=
            "fn rec2020_to_rec709(rgb: vec3<f32>) -> vec3<f32> {\n"
            "  let r =  1.6604910 * rgb.r - 0.5876411 * rgb.g - 0.0728499 * rgb.b;\n"
            "  let g = -0.1245505 * rgb.r + 1.1328999 * rgb.g - 0.0083494 * rgb.b;\n"
            "  let b = -0.0181508 * rgb.r - 0.1005789 * rgb.g + 1.1187297 * rgb.b;\n"
            "  return gamut_compress_rec709(vec3<f32>(r, g, b));\n"
            "}\n";
    }

    wgsl += "fn convert_rgb(rgb: vec3<f32>) -> vec3<f32> {\n";
    switch (mode) {
    case TM::LinearSdrToSrgb:
        wgsl += "  return linear_to_srgb(rgb);\n";
        break;
    case TM::LinearHdrToSrgb:
        wgsl += "  return linear_to_srgb(tonemap_soft_knee(gamut_compress_rec709(rgb * (80.0 / 203.0))));\n";
        break;
    case TM::Hdr10PqToSrgb:
        wgsl += "  return linear_to_srgb(tonemap_soft_knee(rec2020_to_rec709(pq_to_linear_sdr(rgb))));\n";
        break;
    case TM::Hdr10StudioPqToSrgb:
        wgsl +=
            "  let full = clamp((rgb - vec3<f32>(64.0 / 1023.0)) * (1023.0 / 876.0), vec3<f32>(0.0), vec3<f32>(1.0));\n"
            "  return linear_to_srgb(tonemap_soft_knee(rec2020_to_rec709(pq_to_linear_sdr(full))));\n";
        break;
    case TM::StudioSdrToSrgb:
        wgsl += "  return clamp((rgb - vec3<f32>(16.0 / 255.0)) * (255.0 / 219.0), vec3<f32>(0.0), vec3<f32>(1.0));\n";
        break;
    case TM::Rec2020G22ToSrgb:
        wgsl += "  return linear_to_srgb(rec2020_to_rec709(srgb_to_linear(rgb)));\n";
        break;
    case TM::Rec2020StudioG22ToSrgb:
        wgsl +=
            "  let full = clamp((rgb - vec3<f32>(16.0 / 255.0)) * (255.0 / 219.0), vec3<f32>(0.0), vec3<f32>(1.0));\n"
            "  return linear_to_srgb(rec2020_to_rec709(srgb_to_linear(full)));\n";
        break;
    default:
        wgsl += "  return rgb;\n";
        break;
    }
    wgsl += "}\n";

    wgsl += "@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n";
    wgsl += "  let c = textureSampleLevel(src, smp, uv, 0.0);\n";
    if (opaque_alpha) {
        wgsl += "  return vec4<f32>(convert_rgb(c.rgb), 1.0);\n";
    } else {
        wgsl +=
            "  let a = clamp(c.a, 0.0, 1.0);\n"
            "  if (a <= 1e-5) {\n"
            "    return vec4<f32>(0.0, 0.0, 0.0, 0.0);\n"
            "  }\n"
            "  return vec4<f32>(convert_rgb(c.rgb / a) * a, a);\n";
    }
    wgsl += "}\n";
    return wgsl;
}

}  // namespace playgta6::gpu::d3d12_guest::xbox::presentx_color
