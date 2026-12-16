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

// Lossless same-bpp bit-exact reinterpret twin target format for cross-type integer <-> float/unorm
// views that WebGPU forbids directly (0 = none; leave to sample-type dummy / hints):
//   - If the D3D12 SRV already requested an explicit same-bpp non-depth non-BC view_format that
//     satisfies layout_sample_type (and filterability), honor view_format directly (exact bitcast).
//   - r8/rg8/rgba8/rgb10a2 uint/sint -> unorm/snorm on float/unfilterable-float entries
//     (filtered textureSampleLevel on byte-packed textures cannot use --sample-type-hints).
//   - r32/rg32/rgba32 uint/sint -> r32/rg32/rgba32 float on unfilterable-float entries (or filterable
//     float when float32-filterable is active) so untyped RDNA2 image_load -> texture_*<f32> +
//     bitcast<u32> (e.g. 32x32x64 3D r32uint volumetric lighting tables) receives exact raw 32-bit
//     texel bits without binding a zero dummy.
//   - non-depth, non-BC textures on uint (4) or sint (3) entries -> same-bpp r8/r16/r32/rg32/rgba32
//     uint/sint so textureLoad + bitcast / packed-word reads receive exact raw texel bits.
inline uint8_t bitcast_twin_target_format(uint8_t src_format, uint8_t layout_sample_type,
                                          uint8_t view_format = 0, bool float32_filterable = false) {
    if (!format_valid(src_format) || format_is_depth_or_stencil(src_format) || format_is_bc(src_format)) return 0;
    const FormatInfo& fi = format_info(src_format);
    if (fi.block_w != 1 || fi.block_h != 1 || fi.bytes == 0) return 0;
    if (view_format != 0 && view_format != src_format && format_valid(view_format) &&
        !format_is_depth_or_stencil(view_format) && !format_is_bc(view_format)) {
        const FormatInfo& vfi = format_info(view_format);
        if (vfi.block_w == 1 && vfi.block_h == 1 && vfi.bytes == fi.bytes &&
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

}  // namespace playgta6::gpu::native_exec
