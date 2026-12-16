// Buffer bindings fitted into the device's binding-size rules before CreateBindGroup: Dawn rejects a
// uniform binding over maxUniformBufferBindingSize (64 KiB, the D3D12 CBV maximum the title's shaders
// address anyway), a storage binding over maxStorageBufferBindingSize or not a multiple of 4, and a
// binding under the layout's minBindingSize. A rejected bind group invalidates every pass that sets it.
// Pure; no GPU involved.
#pragma once

#include <algorithm>
#include <cstdint>

#include "gpu/native_exec/layout_model.h"

namespace playgta6::gpu::native_exec {

struct BufferBindingFit {
    bool ok = true;         // false: no range of the buffer fits; bind a dummy
    uint64_t size = 0;      // the explicit size to bind (never "whole")
    bool clamped = false;   // the requested / whole range was cut to the device maximum or to 4 bytes
    bool extended = false;  // the range was grown within the buffer to the minimum size
    // allow_pad only: the buffer ends before offset + min_binding. Bind a copy of `size` (= min_binding)
    // bytes holding the `data_size` bytes of the range and zero past them (a padded twin of the range).
    bool padded = false;
    uint64_t data_size = 0;
};

// buffer_size: the buffer's size (0 = unknown: nothing is fitted, size 0 = whole). requested: 0 = whole.
// min_binding: the layout entry's minBindingSize (0 = none). max_binding: the device limit for the kind.
// allow_pad: a range the buffer cannot extend to min_binding comes back padded instead of !ok.
inline BufferBindingFit fit_buffer_binding(bool storage, uint64_t buffer_size, uint64_t offset, uint64_t requested,
                                           uint64_t min_binding, uint64_t max_binding, bool allow_pad = false) {
    BufferBindingFit f;
    if (buffer_size == 0) {
        f.size = requested;
        return f;
    }
    if (offset >= buffer_size) {
        f.ok = false;
        return f;
    }
    const uint64_t remaining = buffer_size - offset;
    uint64_t size = requested ? std::min(requested, remaining) : remaining;
    if (max_binding && size > max_binding) {
        size = max_binding;
        f.clamped = true;
    }
    if (storage && size % 4) {
        size &= ~uint64_t{3};
        f.clamped = true;
    }
    if (min_binding && size < min_binding) {
        if (max_binding && min_binding > max_binding) {
            f.ok = false;
            return f;
        }
        if (remaining < min_binding) {
            // As far as the buffer goes (what an extension in place would bind), in whole 4-byte words.
            const uint64_t data = remaining & ~uint64_t{3};
            if (!allow_pad || data == 0) {
                f.ok = false;
                return f;
            }
            f.padded = true;
            f.data_size = data;
            f.size = (min_binding + 3) & ~uint64_t{3};
            return f;
        }
        size = min_binding;
        f.extended = true;
    }
    if (size == 0) {
        f.ok = false;
        return f;
    }
    f.size = size;
    return f;
}

// An integer-format view (r32uint, rgba8sint, ...) bound to a float / unfilterable-float / depth layout
// entry, or a non-integer view bound to a sint / uint entry (or the wrong signedness): Dawn rejects the
// bind group ("None of the supported sample types (Uint) ... match the expected sample types (Float)").
// Depth formats are left to depth_sample_type_mismatch / pick_depth_read.
// layout_sample_type: 0 float, 1 unfilterable-float, 2 depth, 3 sint, 4 uint.
inline bool integer_sample_type_mismatch(uint8_t layout_sample_type, uint8_t format) {
    if (!format_valid(format) || format_is_depth(format)) return false;
    const WgslSampleType actual = texture_sample_type(format, true);
    const bool actual_int = actual == WgslSampleType::Sint || actual == WgslSampleType::Uint;
    if (layout_sample_type == 3) return actual != WgslSampleType::Sint;
    if (layout_sample_type == 4) return actual != WgslSampleType::Uint;
    return actual_int;
}

// A float (filterable) layout entry bound to a view WebGPU samples only as unfilterable-float: the
// 16-bit normalized formats (r16unorm & co., "texture-formats-tier1") and, without "float32-filterable",
// the 32-bit float ones. The entry is paired with a filtering sampler, so Dawn rejects the bind group
// ("None of the supported sample types (UnfilterableFloat) ... match the expected sample types (Float)").
// layout_sample_type: 0 float, 1 unfilterable-float, 2 depth, 3 sint, 4 uint.
inline bool format_is_norm16(uint8_t format) {
    if (!format_valid(format) || format_is_depth(format)) return false;
    const std::string_view n = format_info(format).name;
    return n.find("16unorm") != std::string_view::npos || n.find("16snorm") != std::string_view::npos;
}
// Component count of a 16-bit normalized format code (r16 -> 1, rg16 -> 2, rgba16 -> 4), 0 for any other.
inline uint32_t norm16_components(uint8_t format) {
    if (!format_is_norm16(format)) return 0;
    const std::string_view n = format_info(format).name;
    return n.rfind("rgba16", 0) == 0 ? 4u : n.rfind("rg16", 0) == 0 ? 2u : 1u;
}
inline bool unfilterable_float_mismatch(uint8_t layout_sample_type, uint8_t format, bool float32_filterable) {
    if (layout_sample_type != 0 || !format_valid(format) || format_is_depth(format)) return false;
    return format_is_norm16(format) || (format_is_float32(format) && !float32_filterable);
}

// True when an explicit SRV view_format requests a different non-depth, non-BC format than
// tex_format (excluding native linear <-> sRGB siblings), which WebGPU forbids on CreateView
// directly and must route through a same-bpp bitcast_twin.
inline bool cross_type_view_needs_bitcast_twin(uint8_t tex_format, uint8_t view_format) noexcept {
    if (!view_format || view_format == tex_format || !format_valid(tex_format) || !format_valid(view_format))
        return false;
    if (format_is_depth_or_stencil(tex_format) || format_is_depth_or_stencil(view_format)) return false;
    if (format_is_bc(tex_format) || format_is_bc(view_format)) return false;
    return srgb_sibling(tex_format) != view_format;
}

inline constexpr uint8_t kTwinFormatMask = 0x3Fu;     // format code (1..63) inside tagged twin keys
inline constexpr uint8_t kTwinTagMask = 0xC0u;        // 0x00 same-bpp bitcast, 0x40 norm16 convert, 0x80 cube, 0xC0 stencil
inline constexpr uint8_t kNorm16ConvertTag = 0x40u;   // cross-type norm16 SRV -> filterable float twin
inline constexpr uint8_t kCubeTwinTag = 0x80u;        // 2D (<6 layers or non-square) -> 6-layer square Cube twin
inline constexpr uint8_t kStencilConvertTag = 0xC0u;  // stencil plane -> rg8unorm / rg16sint / depth32float twin

// Lossless same-bpp bit-exact reinterpret twin target format for cross-type integer <-> float/unorm
// views that WebGPU forbids directly (0 = none; leave to norm16_cross_type / sample-type hints):
//   - If the D3D12 SRV already requested an explicit same-bpp non-depth non-BC view_format that
//     satisfies layout_sample_type (and filterability / tier1), honor view_format directly.
//   - r8/rg8/rgba8/rgb10a2 uint/sint -> unorm/snorm on float/unfilterable-float entries.
//   - r32/rg32/rgba32 uint/sint -> r32/rg32/rgba32 float on unfilterable-float entries (or filterable
//     float when float32-filterable is active).
//   - non-depth, non-BC textures on uint (4) or sint (3) entries -> same-bpp uint/sint.
inline uint8_t bitcast_twin_target_format(uint8_t src_format, uint8_t layout_sample_type,
                                          uint8_t view_format = 0, bool float32_filterable = false,
                                          bool texture_formats_tier1 = true) {
    if (!format_valid(src_format) || format_is_depth_or_stencil(src_format) || format_is_bc(src_format)) return 0;
    const FormatInfo& fi = format_info(src_format);
    if (fi.block_w != 1 || fi.block_h != 1 || fi.bytes == 0) return 0;
    if (view_format != 0 && view_format != src_format && format_valid(view_format) &&
        !format_is_depth_or_stencil(view_format) && !format_is_bc(view_format)) {
        const FormatInfo& vfi = format_info(view_format);
        if (vfi.block_w == 1 && vfi.block_h == 1 && vfi.bytes == fi.bytes &&
            (!format_is_norm16(view_format) || texture_formats_tier1) &&
            !integer_sample_type_mismatch(layout_sample_type, view_format) &&
            !unfilterable_float_mismatch(layout_sample_type, view_format, float32_filterable)) {
            return view_format;
        }
    }
    if (layout_sample_type <= 1) {
        switch (src_format) {
            case 3u:  return 1u;   // r8uint -> r8unorm
            case 4u:  return 2u;   // r8sint -> r8snorm
            case 12u: return 10u;  // rg8uint -> rg8unorm
            case 13u: return 11u;  // rg8sint -> rg8snorm
            case 14u:              // r32uint -> r32float
            case 15u:              // r32sint -> r32float
                return (layout_sample_type == 1u || float32_filterable) ? 16u : 0u;
            case 25u: return 22u;  // rgba8uint -> rgba8unorm
            case 26u: return 24u;  // rgba8sint -> rgba8snorm
            case 30u: return 31u;  // rgb10a2uint -> rgb10a2unorm
            case 33u:              // rg32uint -> rg32float
            case 34u:              // rg32sint -> rg32float
                return (layout_sample_type == 1u || float32_filterable) ? 35u : 0u;
            case 41u:              // rgba32uint -> rgba32float
            case 42u:              // rgba32sint -> rgba32float
                return (layout_sample_type == 1u || float32_filterable) ? 43u : 0u;
            default:  return 0;    // r16uint/rg16uint/rgba16uint without float view_format stay on sample_type_hints
        }
    }
    if (layout_sample_type == 4) {
        switch (fi.bytes) {
            case 1: return 3u;   // r8uint
            case 2: return 7u;   // r16uint
            case 4: return 14u;  // r32uint
            case 8: return 33u;  // rg32uint
            case 16: return 41u; // rgba32uint
            default: return 0;
        }
    }
    if (layout_sample_type == 3) {
        switch (fi.bytes) {
            case 1: return 4u;   // r8sint
            case 2: return 8u;   // r16sint
            case 4: return 15u;  // r32sint
            case 8: return 34u;  // rg32sint
            case 16: return 42u; // rgba32sint
            default: return 0;
        }
    }
    return 0;
}

// Target format code for a norm16 filterable float twin (r32/rg32/rgba32float when float32-filterable,
// else r16/rg16/rgba16float).
inline uint8_t norm16_twin_format_code(uint8_t norm16_fmt, bool float32_filterable) {
    const uint32_t comps = norm16_components(norm16_fmt);
    if (comps == 0) return 0;
    if (float32_filterable) return comps == 4u ? 43u : comps == 2u ? 35u : 16u;
    return comps == 4u ? 40u : comps == 2u ? 21u : 9u;
}

// When a D3D12 SRV requests an explicit norm16 view_format (r16/rg16/rgba16 unorm/snorm) over a
// different same-bpp backing texture (e.g. r16uint/r16sint/r16float/r32uint) on a filterable float
// entry (layout_sample_type == 0) or a device without texture-formats-tier1, WebGPU cannot bind
// norm16 directly: route through a lossless filterable float conversion twin (kNorm16ConvertTag).
inline uint8_t norm16_cross_type_target_format(uint8_t src_format, uint8_t layout_sample_type,
                                               uint8_t view_format, bool texture_formats_tier1 = false) {
    if (layout_sample_type > 1 || view_format == 0 || view_format == src_format) return 0;
    if (!format_valid(src_format) || format_is_depth_or_stencil(src_format) || format_is_bc(src_format)) return 0;
    if (!format_is_norm16(view_format)) return 0;
    if (layout_sample_type == 1 && texture_formats_tier1) return 0;  // direct bitcast_twin serves unfilterable
    if (format_info(src_format).bytes != format_info(view_format).bytes) return 0;
    switch (src_format) {
        case 5u: case 6u: case 7u: case 8u: case 9u:
        case 14u: case 15u: case 16u:
        case 17u: case 18u: case 19u: case 20u: case 21u:
        case 33u: case 34u: case 35u:
        case 36u: case 37u: case 38u: case 39u: case 40u:
            return view_format;
        default:
            return 0;
    }
}

// Format-aware depth32float copy shader (float/unorm/BC/uint/sint/depth, single-sample or MSAA sample 0).
inline std::string float_depth_twin_wgsl_for(uint8_t src_format, uint32_t sample_count) {
    const bool ms = sample_count > 1;
    std::string code =
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
        "  return vec4f(p[i], 0.0, 1.0);\n}\n";
    if (format_is_depth(src_format)) {
        code += ms ? "@group(0) @binding(0) var src: texture_depth_multisampled_2d;\n"
                   : "@group(0) @binding(0) var src: texture_depth_2d;\n";
        code += "@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {\n"
                "  return clamp(textureLoad(src, vec2i(pos.xy), 0), 0.0, 1.0);\n}\n";
        return code;
    }
    const WgslSampleType st = texture_sample_type(src_format, true);
    if (st == WgslSampleType::Uint) {
        code += ms ? "@group(0) @binding(0) var src: texture_multisampled_2d<u32>;\n"
                   : "@group(0) @binding(0) var src: texture_2d<u32>;\n";
        const char* expr = (src_format == 14u || src_format == 33u || src_format == 41u) ? "bitcast<f32>(v)"
                           : (src_format == 7u || src_format == 19u || src_format == 38u) ? "(f32(v) / 65535.0)"
                           : src_format == 30u                                            ? "(f32(v) / 1023.0)"
                                                                                          : "(f32(v) / 255.0)";
        code += "@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {\n"
                "  let v = textureLoad(src, vec2i(pos.xy), 0).x;\n  return clamp(";
        code += expr;
        code += ", 0.0, 1.0);\n}\n";
        return code;
    }
    if (st == WgslSampleType::Sint) {
        code += ms ? "@group(0) @binding(0) var src: texture_multisampled_2d<i32>;\n"
                   : "@group(0) @binding(0) var src: texture_2d<i32>;\n";
        const char* expr = (src_format == 15u || src_format == 34u || src_format == 42u) ? "bitcast<f32>(v)"
                           : (src_format == 8u || src_format == 20u || src_format == 39u) ? "(f32(v) / 32767.0)"
                                                                                          : "(f32(v) / 127.0)";
        code += "@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {\n"
                "  let v = textureLoad(src, vec2i(pos.xy), 0).x;\n  return clamp(";
        code += expr;
        code += ", 0.0, 1.0);\n}\n";
        return code;
    }
    code += ms ? "@group(0) @binding(0) var src: texture_multisampled_2d<f32>;\n"
               : "@group(0) @binding(0) var src: texture_2d<f32>;\n";
    code += "@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {\n"
            "  return clamp(textureLoad(src, vec2i(pos.xy), 0).x, 0.0, 1.0);\n}\n";
    return code;
}

// MSAA depth / stencil sample-0 copy shader for non-multisampled layout entries.
inline std::string depth_twin_ms_wgsl(DepthRead kind, uint8_t src_format) {
    if (kind == DepthRead::TwinStencilRG8) {
        return "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
               "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
               "  return vec4f(p[i], 0.0, 1.0);\n}\n"
               "@group(0) @binding(0) var src: texture_multisampled_2d<u32>;\n"
               "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec2<u32> {\n"
               "  let s = textureLoad(src, vec2i(pos.xy), 0).x;\n"
               "  return vec2<u32>(s, s);\n}\n";
    }
    std::string raw;
    if (src_format == 45u) raw = "u32(round(d * 65535.0))";
    else if (src_format == 46u || src_format == 47u) raw = "u32(round(d * 16777215.0))";
    else raw = "bitcast<u32>(d)";
    std::string out_ty = "f32", expr = "d";
    if (kind == DepthRead::TwinU32) { out_ty = "u32"; expr = raw; }
    else if (kind == DepthRead::TwinS32) { out_ty = "i32"; expr = "bitcast<i32>(" + raw + ")"; }
    return std::string("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
                       "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
                       "  return vec4f(p[i], 0.0, 1.0);\n}\n"
                       "@group(0) @binding(0) var src: texture_depth_multisampled_2d;\n"
                       "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) ") +
           out_ty + " {\n  let d = textureLoad(src, vec2i(pos.xy), 0);\n  return " + expr + ";\n}\n";
}

// Cross-type 16-bit / 32-bit raw bits -> normalized unorm16 / snorm16 float twin copy shader.
inline std::string norm16_convert_wgsl(uint8_t src_format, uint8_t view_norm_format, bool vol) {
    const WgslSampleType st = texture_sample_type(src_format, true);
    const char* elem = st == WgslSampleType::Uint ? "u32" : st == WgslSampleType::Sint ? "i32" : "f32";
    std::string code;
    if (vol) {
        code = "struct VO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slice: u32 };\n"
               "@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) s: u32) -> VO {\n"
               "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
               "  var o: VO; o.pos = vec4f(p[i], 0.0, 1.0); o.slice = s; return o;\n}\n"
               "@group(0) @binding(0) var src: texture_3d<";
    } else {
        code = "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
               "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
               "  return vec4f(p[i], 0.0, 1.0);\n}\n"
               "@group(0) @binding(0) var src: texture_2d<";
    }
    code += elem;
    code += ">;\n@fragment fn fs(";
    code += vol ? "v: VO" : "@builtin(position) pos: vec4f";
    code += ") -> @location(0) vec4f {\n  let raw = textureLoad(src, ";
    code += vol ? "vec3i(vec2i(v.pos.xy), i32(v.slice))" : "vec2i(pos.xy)";
    code += ", 0);\n";
    if (src_format == 7u || src_format == 19u || src_format == 38u) {
        code += "  let u = raw & vec4u(0xFFFFu);\n";
    } else if (src_format == 8u || src_format == 20u || src_format == 39u) {
        code += "  let u = bitcast<vec4u>(raw) & vec4u(0xFFFFu);\n";
    } else if (src_format == 9u || src_format == 21u || src_format == 40u) {
        code += "  let p0 = pack2x16float(raw.xy); let p1 = pack2x16float(raw.zw);\n"
                "  let u = vec4u(p0 & 0xFFFFu, p0 >> 16u, p1 & 0xFFFFu, p1 >> 16u);\n";
    } else if (src_format == 5u || src_format == 17u || src_format == 36u) {
        code += "  let u = vec4u(round(clamp(raw, vec4f(0.0), vec4f(1.0)) * 65535.0));\n";
    } else if (src_format == 6u || src_format == 18u || src_format == 37u) {
        code += "  let s16 = vec4i(round(clamp(raw, vec4f(-1.0), vec4f(1.0)) * 32767.0));\n"
                "  let u = bitcast<vec4u>(s16) & vec4u(0xFFFFu);\n";
    } else if (src_format == 14u || src_format == 33u) {
        code += "  let u = vec4u(raw.x & 0xFFFFu, raw.x >> 16u, raw.y & 0xFFFFu, raw.y >> 16u);\n";
    } else {  // 15, 16, 34, 35
        code += "  let b = bitcast<vec4u>(raw);\n"
                "  let u = vec4u(b.x & 0xFFFFu, b.x >> 16u, b.y & 0xFFFFu, b.y >> 16u);\n";
    }
    const bool is_snorm = view_norm_format == 6u || view_norm_format == 18u || view_norm_format == 37u;
    if (is_snorm) {
        code += "  let s = bitcast<vec4i>(u << vec4u(16u)) >> vec4u(16u);\n"
                "  return clamp(vec4f(s) / 32767.0, vec4f(-1.0), vec4f(1.0));\n}\n";
    } else {
        code += "  return vec4f(u) / 65535.0;\n}\n";
    }
    return code;
}

// Stencil-plane copy shader for float (rg8unorm=10), sint (rg16sint=20), or depth (depth32float=48) entries.
inline std::string stencil_convert_wgsl(uint8_t target_format, bool ms) {
    std::string code =
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
        "  return vec4f(p[i], 0.0, 1.0);\n}\n";
    code += ms ? "@group(0) @binding(0) var src: texture_multisampled_2d<u32>;\n"
               : "@group(0) @binding(0) var src: texture_2d<u32>;\n";
    if (target_format == 48u) {
        code += "@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {\n"
                "  let s = textureLoad(src, vec2i(pos.xy), 0).x;\n"
                "  return clamp(f32(s) / 255.0, 0.0, 1.0);\n}\n";
    } else if (target_format == 20u) {
        code += "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec2i {\n"
                "  let s = i32(textureLoad(src, vec2i(pos.xy), 0).x);\n"
                "  return vec2i(s, s);\n}\n";
    } else {
        code += "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n"
                "  let f = f32(textureLoad(src, vec2i(pos.xy), 0).x) / 255.0;\n"
                "  return vec4f(f, f, 0.0, 1.0);\n}\n";
    }
    return code;
}

// UV-scaled fullscreen copy shader for non-square or format-converting 2D -> 6-layer square Cube twins.
inline std::string cube_blit_wgsl(uint8_t src_format, uint8_t dst_format) {
    std::string code =
        "struct VsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };\n"
        "@vertex fn vs(@builtin(vertex_index) vid: u32) -> VsOut {\n"
        "  let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);\n"
        "  var o: VsOut; o.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2f(x, y); return o;\n}\n";
    const bool src_depth = format_is_depth(src_format);
    const WgslSampleType sst = texture_sample_type(src_format, true);
    const WgslSampleType dst_st = texture_sample_type(dst_format, true);
    code += src_depth                       ? "@group(0) @binding(0) var src: texture_depth_2d;\n"
            : sst == WgslSampleType::Uint   ? "@group(0) @binding(0) var src: texture_2d<u32>;\n"
            : sst == WgslSampleType::Sint   ? "@group(0) @binding(0) var src: texture_2d<i32>;\n"
                                            : "@group(0) @binding(0) var src: texture_2d<f32>;\n";
    const char* coord_setup =
        "  let dims = vec2f(textureDimensions(src, 0));\n"
        "  let max_c = max(vec2i(dims) - vec2i(1), vec2i(0));\n"
        "  let coord = clamp(vec2i(in.uv * dims), vec2i(0), max_c);\n";
    if (dst_format == 48u) {
        code += "@fragment fn fs(in: VsOut) -> @builtin(frag_depth) f32 {\n";
        code += coord_setup;
        if (src_depth) code += "  return clamp(textureLoad(src, coord, 0), 0.0, 1.0);\n}\n";
        else if (sst == WgslSampleType::Uint) {
            const char* e = (src_format == 14u || src_format == 33u || src_format == 41u) ? "bitcast<f32>(v)"
                            : (src_format == 7u || src_format == 19u || src_format == 38u) ? "(f32(v) / 65535.0)"
                            : src_format == 30u ? "(f32(v) / 1023.0)" : "(f32(v) / 255.0)";
            code += std::string("  let v = textureLoad(src, coord, 0).x; return clamp(") + e + ", 0.0, 1.0);\n}\n";
        } else if (sst == WgslSampleType::Sint) {
            const char* e = (src_format == 15u || src_format == 34u || src_format == 42u) ? "bitcast<f32>(v)"
                            : (src_format == 8u || src_format == 20u || src_format == 39u) ? "(f32(v) / 32767.0)"
                            : "(f32(v) / 127.0)";
            code += std::string("  let v = textureLoad(src, coord, 0).x; return clamp(") + e + ", 0.0, 1.0);\n}\n";
        } else {
            code += "  return clamp(textureLoad(src, coord, 0).x, 0.0, 1.0);\n}\n";
        }
        return code;
    }
    auto depth_raw = [&]() -> const char* {
        if (src_format == 45u) return "u32(round(d * 65535.0))";
        if (src_format == 46u || src_format == 47u) return "u32(round(d * 16777215.0))";
        return "bitcast<u32>(d)";
    };
    if (dst_st == WgslSampleType::Uint) {
        code += "@fragment fn fs(in: VsOut) -> @location(0) vec4u {\n";
        code += coord_setup;
        if (src_depth) code += std::string("  let d = textureLoad(src, coord, 0); return vec4u(") + depth_raw() + ", 0u, 0u, 1u);\n}\n";
        else if (src_format == 44u) code += "  let s = textureLoad(src, coord, 0).x; return vec4u(s, s, 0u, 1u);\n}\n";
        else if (sst == WgslSampleType::Uint) code += "  return textureLoad(src, coord, 0);\n}\n";
        else code += "  return bitcast<vec4u>(textureLoad(src, coord, 0));\n}\n";
        return code;
    }
    if (dst_st == WgslSampleType::Sint) {
        code += "@fragment fn fs(in: VsOut) -> @location(0) vec4i {\n";
        code += coord_setup;
        if (src_depth) code += std::string("  let d = textureLoad(src, coord, 0); return vec4i(bitcast<i32>(") + depth_raw() + "), 0, 0, 1);\n}\n";
        else if (src_format == 44u) code += "  let s = i32(textureLoad(src, coord, 0).x); return vec4i(s, s, 0, 1);\n}\n";
        else if (sst == WgslSampleType::Sint) code += "  return textureLoad(src, coord, 0);\n}\n";
        else code += "  return bitcast<vec4i>(textureLoad(src, coord, 0));\n}\n";
        return code;
    }
    code += "@fragment fn fs(in: VsOut) -> @location(0) vec4f {\n";
    code += coord_setup;
    if (src_depth) {
        code += "  let d = textureLoad(src, coord, 0); return vec4f(d, d, d, 1.0);\n}\n";
    } else if (src_format == 44u) {
        code += "  let f = f32(textureLoad(src, coord, 0).x) / 255.0; return vec4f(f, f, 0.0, 1.0);\n}\n";
    } else if (sst == WgslSampleType::Uint) {
        if (src_format == 14u || src_format == 33u || src_format == 41u)
            code += "  return bitcast<vec4f>(textureLoad(src, coord, 0));\n}\n";
        else if (src_format == 30u)
            code += "  let v = textureLoad(src, coord, 0); return vec4f(vec3f(v.xyz) / 1023.0, f32(v.w) / 3.0);\n}\n";
        else if (src_format == 7u || src_format == 19u || src_format == 38u)
            code += "  return vec4f(textureLoad(src, coord, 0)) / 65535.0;\n}\n";
        else
            code += "  return vec4f(textureLoad(src, coord, 0)) / 255.0;\n}\n";
    } else if (sst == WgslSampleType::Sint) {
        if (src_format == 15u || src_format == 34u || src_format == 42u)
            code += "  return bitcast<vec4f>(textureLoad(src, coord, 0));\n}\n";
        else if (src_format == 8u || src_format == 20u || src_format == 39u)
            code += "  return clamp(vec4f(textureLoad(src, coord, 0)) / 32767.0, vec4f(-1.0), vec4f(1.0));\n}\n";
        else
            code += "  return clamp(vec4f(textureLoad(src, coord, 0)) / 127.0, vec4f(-1.0), vec4f(1.0));\n}\n";
    } else {
        code += "  return textureLoad(src, coord, 0);\n}\n";
    }
    return code;
}

}  // namespace playgta6::gpu::native_exec
