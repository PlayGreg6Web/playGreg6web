#pragma once

// Lossless standard-core-WebGPU storage-texture redirect helpers (#2419, #663).
//
// Core WebGPU excludes narrow integer formats (r8uint/r8sint, r16uint/r16sint, rg8uint/rg8sint,
// rg16uint/rg16sint, rgb10a2uint) from STORAGE_BINDING unless the optional `texture-formats-tier1`
// feature is enabled, while guaranteeing core RenderAttachment + TextureBinding support for every
// one of them. Shaders declaring core 32-bit integer storage formats (r32uint/rg32uint/rgba32uint
// and signed r32sint/rg32sint/rgba32sint) bind a core storage twin, copy in via compute
// textureLoad<u32/i32> -> textureStore, and copy out losslessly via a fullscreen render pass
// (or compute pass when the host texture itself has STORAGE_BINDING).
//
// Also houses the shared float/color storage-redirect format classification and WGSL generators
// extracted from state_bridge.cpp so state_bridge.cpp stays under its file line budget.

#include <cstddef>
#include <cstdint>
#include <string>

#include "abi/playgta6_abi.h"
#include "gpu/pso_cache.h"

namespace playgta6::gpu::bridge {

enum class StorageScalarKind : uint8_t {
    None = 0,
    Float = 1,
    Uint = 2,
    Sint = 3,
};

struct IntFormatSpec {
    StorageScalarKind kind = StorageScalarKind::None;
    uint8_t channels = 0;          // 1, 2, or 4
    uint8_t bits_per_channel = 0;  // 8, 10, 16, or 32
    bool renderable_core = false;  // core WebGPU RenderAttachment support (no optional features)
    bool storage_core = false;     // core WebGPU StorageBinding support (no optional features)
    bool storage_tier1 = false;    // texture-formats-tier1 StorageBinding support
    uint8_t core_twin_format = 0;  // preferred lossless core WebGPU storage twin (WgpuTextureFormat)
};

inline constexpr IntFormatSpec int_format_spec(uint8_t code) noexcept {
    using F = pso::WgpuTextureFormat;
    using K = StorageScalarKind;
    constexpr uint8_t kR32U = static_cast<uint8_t>(F::R32Uint);
    constexpr uint8_t kR32S = static_cast<uint8_t>(F::R32Sint);
    constexpr uint8_t kRg32U = static_cast<uint8_t>(F::Rg32Uint);
    constexpr uint8_t kRg32S = static_cast<uint8_t>(F::Rg32Sint);
    constexpr uint8_t kRgba8U = static_cast<uint8_t>(F::Rgba8Uint);
    constexpr uint8_t kRgba8S = static_cast<uint8_t>(F::Rgba8Sint);
    constexpr uint8_t kRgba16U = static_cast<uint8_t>(F::Rgba16Uint);
    constexpr uint8_t kRgba16S = static_cast<uint8_t>(F::Rgba16Sint);
    constexpr uint8_t kRgba32U = static_cast<uint8_t>(F::Rgba32Uint);
    constexpr uint8_t kRgba32S = static_cast<uint8_t>(F::Rgba32Sint);
    switch (static_cast<F>(code)) {
        // Non-core integer formats (core RenderAttachment + TextureBinding; StorageBinding requires tier1).
        case F::R8Uint:      return {K::Uint, 1,  8, true, false, true, kR32U};
        case F::R8Sint:      return {K::Sint, 1,  8, true, false, true, kR32S};
        case F::R16Uint:     return {K::Uint, 1, 16, true, false, true, kR32U};
        case F::R16Sint:     return {K::Sint, 1, 16, true, false, true, kR32S};
        case F::Rg8Uint:     return {K::Uint, 2,  8, true, false, true, kRg32U};
        case F::Rg8Sint:     return {K::Sint, 2,  8, true, false, true, kRg32S};
        case F::Rg16Uint:    return {K::Uint, 2, 16, true, false, true, kRg32U};
        case F::Rg16Sint:    return {K::Sint, 2, 16, true, false, true, kRg32S};
        case F::Rgb10a2Uint: return {K::Uint, 4, 10, true, false, true, kRgba32U};
        // Core integer storage formats (always support StorageBinding and RenderAttachment).
        case F::R32Uint:     return {K::Uint, 1, 32, true, true, false, kR32U};
        case F::R32Sint:     return {K::Sint, 1, 32, true, true, false, kR32S};
        case F::Rg32Uint:    return {K::Uint, 2, 32, true, true, false, kRg32U};
        case F::Rg32Sint:    return {K::Sint, 2, 32, true, true, false, kRg32S};
        case F::Rgba8Uint:   return {K::Uint, 4,  8, true, true, false, kRgba8U};
        case F::Rgba8Sint:   return {K::Sint, 4,  8, true, true, false, kRgba8S};
        case F::Rgba16Uint:  return {K::Uint, 4, 16, true, true, false, kRgba16U};
        case F::Rgba16Sint:  return {K::Sint, 4, 16, true, true, false, kRgba16S};
        case F::Rgba32Uint:  return {K::Uint, 4, 32, true, true, false, kRgba32U};
        case F::Rgba32Sint:  return {K::Sint, 4, 32, true, true, false, kRgba32S};
        default:             return {};
    }
}

inline constexpr bool is_int_format(uint8_t code) noexcept {
    return int_format_spec(code).kind != StorageScalarKind::None;
}

inline constexpr bool is_uint_format(uint8_t code) noexcept {
    return int_format_spec(code).kind == StorageScalarKind::Uint;
}

inline constexpr bool is_sint_format(uint8_t code) noexcept {
    return int_format_spec(code).kind == StorageScalarKind::Sint;
}

// True for integer formats that lack core WebGPU StorageBinding (require texture-formats-tier1
// for native storage) yet support core RenderAttachment + TextureBinding for lossless redirect.
inline constexpr bool is_noncore_int_storage_format(uint8_t code) noexcept {
    const IntFormatSpec s = int_format_spec(code);
    return s.kind != StorageScalarKind::None && !s.storage_core && s.renderable_core;
}

inline constexpr bool is_renderable_uav_int_format(pso::WgpuTextureFormat format) noexcept {
    return is_noncore_int_storage_format(static_cast<uint8_t>(format));
}

// Preferred core WebGPU storage twin for an integer format (0 for non-integer formats).
// Maps R8Uint/R16Uint -> R32Uint, Rg8Uint/Rg16Uint -> Rg32Uint, Rgb10a2Uint -> Rgba32Uint,
// R8Sint/R16Sint -> R32Sint, Rg8Sint/Rg16Sint -> Rg32Sint, and core integer formats to themselves.
inline constexpr uint8_t preferred_int_storage_intermediate_format(uint8_t code) noexcept {
    return int_format_spec(code).core_twin_format;
}

// Float/normalized formats WGSL can declare as a write-only storage texture under `features`.
inline bool convertible_float_storage_format(uint8_t code, uint32_t features) noexcept {
    using F = pso::WgpuTextureFormat;
    switch (static_cast<F>(code)) {
        case F::Rgba8Unorm:
        case F::Rgba8Snorm:
        case F::Rgba16Float:
        case F::R32Float:
        case F::Rg32Float:
        case F::Rgba32Float:
            return true;
        case F::Bgra8Unorm:
            return (features & pso::WgpuFeature::Bgra8UnormStorage) != 0;
        case F::R8Unorm:
        case F::R8Snorm:
        case F::Rg8Unorm:
        case F::Rg8Snorm:
        case F::R16Unorm:
        case F::R16Snorm:
        case F::R16Float:
        case F::Rg16Unorm:
        case F::Rg16Snorm:
        case F::Rg16Float:
        case F::Rgba16Unorm:
        case F::Rgba16Snorm:
        case F::Rgb10a2Unorm:
        case F::Rg11b10Ufloat:
            return (features & pso::WgpuFeature::TextureFormatsTier1) != 0;
        default:
            return false;
    }
}

// Integer formats WGSL can declare as a write-only storage texture under `features`.
inline bool convertible_int_storage_format(uint8_t code, uint32_t features) noexcept {
    const IntFormatSpec s = int_format_spec(code);
    if (s.kind == StorageScalarKind::None) {
        return false;
    }
    if (s.storage_core) {
        return true;
    }
    return s.storage_tier1 && (features & pso::WgpuFeature::TextureFormatsTier1) != 0;
}

// Any float/normalized or integer format supporting STORAGE_BINDING under `features`.
inline bool convertible_storage_format(uint8_t code, uint32_t features) noexcept {
    return convertible_float_storage_format(code, features) || convertible_int_storage_format(code, features);
}

// Renderable float/color formats that can receive UAV copy-out via a fullscreen render pass when
// the host WebGPU device lacks STORAGE_BINDING for the format.
inline bool renderable_float_storage_fallback(uint8_t code, uint32_t features) noexcept {
    using F = pso::WgpuTextureFormat;
    switch (static_cast<F>(code)) {
        case F::Rgba8Unorm:
        case F::Rgba8UnormSrgb:
        case F::Bgra8Unorm:
        case F::Bgra8UnormSrgb:
        case F::R8Unorm:
        case F::Rg8Unorm:
        case F::R16Float:
        case F::Rg16Float:
        case F::Rgba16Float:
        case F::R32Float:
        case F::Rg32Float:
        case F::Rgba32Float:
        case F::Rgb10a2Unorm:
            return true;
        case F::Rg11b10Ufloat:
            return (features & pso::WgpuFeature::Rg11b10UfloatRenderable) != 0;
        default:
            return false;
    }
}

// Renderable color or integer formats that can receive UAV copy-out via a fullscreen render pass.
inline bool renderable_color_storage_fallback(uint8_t code, uint32_t features) noexcept {
    return renderable_float_storage_fallback(code, features) || int_format_spec(code).renderable_core;
}

// Non-quantizing core WebGPU storage format chosen for a redirected intermediate when the layout
// does not pin a specific storage format (preserves integer width/signedness and HDR/float range).
inline uint8_t preferred_storage_intermediate_format(uint8_t own_format) noexcept {
    if (const uint8_t int_twin = preferred_int_storage_intermediate_format(own_format); int_twin != 0) {
        return int_twin;
    }
    using F = pso::WgpuTextureFormat;
    switch (static_cast<F>(own_format)) {
        case F::R32Float:
        case F::Rg32Float:
        case F::Rgba32Float:
            return static_cast<uint8_t>(F::Rgba32Float);
        case F::Rgba16Float:
        case F::R16Float:
        case F::Rg16Float:
        case F::Rg11b10Ufloat:
        case F::Rgb10a2Unorm:
        case F::R16Unorm:
        case F::R16Snorm:
        case F::Rg16Unorm:
        case F::Rg16Snorm:
        case F::Rgba16Unorm:
        case F::Rgba16Snorm:
            return static_cast<uint8_t>(F::Rgba16Float);
        case F::Rgba8Snorm:
        case F::R8Snorm:
        case F::Rg8Snorm:
            return static_cast<uint8_t>(F::Rgba8Snorm);
        default:
            return static_cast<uint8_t>(F::Rgba8Unorm);
    }
}

// True when redirecting a float/normalized `target_format` through `inter_format` would clamp
// dynamic range (HDR > 1.0 or signed < 0.0) or quantize channel precision (e.g. Rgba16Float /
// Rg11b10Ufloat / R16Float / R32Float / Rgb10a2Unorm / *Snorm through Rgba8Unorm, or *32Float
// through Rgba16Float).
inline bool is_lossy_float_storage_redirect(uint8_t target_format, uint8_t inter_format) noexcept {
    if (target_format == 0 || inter_format == 0 || target_format == inter_format ||
        is_int_format(target_format) || is_int_format(inter_format)) {
        return false;
    }
    using F = pso::WgpuTextureFormat;
    const F tf = static_cast<F>(target_format);
    const F inf = static_cast<F>(inter_format);
    if (tf == F::R32Float || tf == F::Rg32Float || tf == F::Rgba32Float) {
        return inf != F::R32Float && inf != F::Rg32Float && inf != F::Rgba32Float;
    }
    if (inf == F::Rgba8Unorm || inf == F::Bgra8Unorm || inf == F::R8Unorm || inf == F::Rg8Unorm) {
        switch (tf) {
            case F::Rgba16Float:
            case F::R16Float:
            case F::Rg16Float:
            case F::Rg11b10Ufloat:
            case F::Rgb10a2Unorm:
            case F::R16Unorm:
            case F::R16Snorm:
            case F::Rg16Unorm:
            case F::Rg16Snorm:
            case F::Rgba16Unorm:
            case F::Rgba16Snorm:
            case F::Rgba8Snorm:
            case F::R8Snorm:
            case F::Rg8Snorm:
                return true;
            default:
                return false;
        }
    }
    return false;
}

// True when redirecting `target_format` through an `inter_format` storage intermediate is 100%
// lossless for integer values: matching signedness, `inter_format` is storage-capable under
// `features`, and every channel/bit of `target_format` fits without truncation.
inline bool int_storage_redirect_compatible(uint8_t target_format,
                                            uint8_t inter_format,
                                            uint32_t features) noexcept {
    const IntFormatSpec target = int_format_spec(target_format);
    const IntFormatSpec inter = int_format_spec(inter_format);
    if (target.kind == StorageScalarKind::None || target.kind != inter.kind) {
        return false;
    }
    if (!convertible_int_storage_format(inter_format, features)) {
        return false;
    }
    return inter.channels >= target.channels && inter.bits_per_channel >= target.bits_per_channel;
}

// True when `target_format` can be redirected through `inter_format` under `features` with either
// fullscreen render-pass copy-out (`allow_render_copy_out`) or compute-storage copy-out.
// Enforces strict scalar-kind separation (Float <-> Float, Uint <-> Uint, Sint <-> Sint).
inline bool storage_redirect_formats_compatible(uint8_t target_format,
                                                uint8_t inter_format,
                                                uint32_t features,
                                                bool allow_render_copy_out) noexcept {
    if (is_int_format(target_format)) {
        if (!int_storage_redirect_compatible(target_format, inter_format, features)) {
            return false;
        }
        return allow_render_copy_out ? int_format_spec(target_format).renderable_core
                                     : convertible_int_storage_format(target_format, features);
    }
    if (is_int_format(inter_format)) {
        return false;
    }
    if (allow_render_copy_out) {
        return renderable_float_storage_fallback(target_format, features) &&
               convertible_float_storage_format(inter_format, features);
    }
    return convertible_float_storage_format(target_format, features) &&
           convertible_float_storage_format(inter_format, features);
}

inline GpuTextureSampleType storage_sample_type_for_format(uint8_t format) noexcept {
    switch (int_format_spec(format).kind) {
        case StorageScalarKind::Uint:
            return GpuTextureSampleType::Uint;
        case StorageScalarKind::Sint:
            return GpuTextureSampleType::Sint;
        default:
            return GpuTextureSampleType::UnfilterableFloat;
    }
}

inline const char* storage_wgsl_scalar_type(uint8_t format) noexcept {
    switch (int_format_spec(format).kind) {
        case StorageScalarKind::Uint:
            return "u32";
        case StorageScalarKind::Sint:
            return "i32";
        default:
            return "f32";
    }
}

// Fullscreen-triangle render-pass copy-out WGSL (intermediate -> real 2D/2DArray slice).
// Preserves exact lossless integer bits for uint/sint formats and float values for color formats.
inline std::string storage_render_out_wgsl(uint8_t target_format = 0) {
    const IntFormatSpec spec = int_format_spec(target_format);
    if (spec.kind == StorageScalarKind::None) {
        return "@group(0) @binding(0) var src: texture_2d<f32>;\n"
               "struct VsOut { @builtin(position) pos: vec4<f32> };\n"
               "@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {\n"
               "  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n"
               "  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0));\n"
               "}\n"
               "@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
               "  return textureLoad(src, vec2<i32>(in.pos.xy), 0);\n"
               "}\n";
    }
    const bool is_signed = spec.kind == StorageScalarKind::Sint;
    const char* ty = is_signed ? "i32" : "u32";
    const char* zero = is_signed ? "0i" : "0u";
    std::string ret;
    if (spec.channels == 1) {
        ret = std::string("vec4<") + ty + ">(v.x, " + zero + ", " + zero + ", " + zero + ")";
    } else if (spec.channels == 2) {
        ret = std::string("vec4<") + ty + ">(v.x, v.y, " + zero + ", " + zero + ")";
    } else {
        ret = "v";
    }
    std::string s =
        "@group(0) @binding(0) var src: texture_2d<TY>;\n"
        "struct VsOut { @builtin(position) pos: vec4<f32> };\n"
        "@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {\n"
        "  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n"
        "  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0));\n"
        "}\n"
        "@fragment fn fs_main(in: VsOut) -> @location(0) vec4<TY> {\n"
        "  let v = textureLoad(src, vec2<i32>(in.pos.xy), 0);\n"
        "  return RET;\n"
        "}\n";
    for (size_t pos = s.find("TY"); pos != std::string::npos; pos = s.find("TY", pos + 3)) {
        s.replace(pos, 2, ty);
    }
    s.replace(s.find("RET"), 3, ret);
    return s;
}

// Compute copy-in / compute copy-out WGSL for 2D, 2DArray, and 3D storage redirects.
// Automatically matches <f32> / <u32> / <i32> to `dst_format`.
inline std::string storage_conversion_wgsl(uint8_t dst_format, uint8_t dimension) {
    const char* format = pso::texture_format_name(static_cast<pso::WgpuTextureFormat>(dst_format));
    const char* ty = storage_wgsl_scalar_type(dst_format);
    std::string s;
    switch (static_cast<GpuTextureViewDimension>(dimension)) {
        case GpuTextureViewDimension::Dim3D:
            s = "@group(0) @binding(0) var src: texture_3d<TY>;\n"
                "@group(0) @binding(1) var dst: texture_storage_3d<FMT, write>;\n"
                "@compute @workgroup_size(4, 4, 4)\n"
                "fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
                "  if (any(id >= textureDimensions(dst))) { return; }\n"
                "  textureStore(dst, id, textureLoad(src, id, 0));\n"
                "}\n";
            break;
        case GpuTextureViewDimension::Dim2DArray:
            s = "@group(0) @binding(0) var src: texture_2d_array<TY>;\n"
                "@group(0) @binding(1) var dst: texture_storage_2d_array<FMT, write>;\n"
                "@compute @workgroup_size(8, 8, 1)\n"
                "fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
                "  if (any(id.xy >= textureDimensions(dst)) || id.z >= textureNumLayers(dst)) { return; }\n"
                "  textureStore(dst, id.xy, id.z, textureLoad(src, id.xy, id.z, 0));\n"
                "}\n";
            break;
        default:
            s = "@group(0) @binding(0) var src: texture_2d<TY>;\n"
                "@group(0) @binding(1) var dst: texture_storage_2d<FMT, write>;\n"
                "@compute @workgroup_size(8, 8, 1)\n"
                "fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
                "  if (any(id.xy >= textureDimensions(dst))) { return; }\n"
                "  textureStore(dst, id.xy, textureLoad(src, id.xy, 0));\n"
                "}\n";
            break;
    }
    s.replace(s.find("TY"), 2, ty);
    s.replace(s.find("FMT"), 3, format != nullptr ? format : "rgba8unorm");
    return s;
}

}  // namespace playgta6::gpu::bridge
