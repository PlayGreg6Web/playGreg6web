#pragma once

// Depth/stencil twin format & WGSL helpers + storage-format mismatch hint builder (#2419, #663).
//
// Keeps depth-twin encode/decode shaders and format classification out of state_bridge.cpp so
// Xbox DXGI_FORMAT_D16_UNORM_S8_UINT (118) promoted to Depth24PlusStencil8 encodes/decodes as
// 16-bit unorm (0..65535) instead of falling through to float32 bitcast.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "abi/playgta6_abi.h"
#include "gpu/int_storage_redirect.h"
#include "gpu/pso_cache.h"
#include "gpu/storage_texture_census.h"

namespace playgta6::gpu::bridge {

// Depth plane numeric encoding when mirrored through a uint storage twin (r32uint / r16uint).
// Keeping this distinct from the host WebGPU format ensures:
//   - Xbox D16_UNORM_S8_UINT (118) promoted to Depth24PlusStencil8 encodes/decodes as 16-bit unorm;
//   - D32_FLOAT_S8X24_UINT / R32G8X24_TYPELESS falling back to Depth24PlusStencil8 (when the
//     depth32float-stencil8 feature is absent) still encodes/decodes as IEEE-754 float32 bits
//     (`bitcast<u32>(d)` / `bitcast<f32>(v.x)`) instead of mis-encoding as 24-bit unorm!
enum class DepthTwinEncoding : uint8_t {
    Float32 = 0,
    Unorm24 = 1,
    Unorm16 = 2,
};

// True when the depth texture's guest depth plane is 16-bit unorm (0..65535), including Xbox
// DXGI_FORMAT_D16_UNORM_S8_UINT (118) and R16_UNORM_X8_TYPELESS (119) promoted to WebGPU
// Depth24PlusStencil8.
inline bool is_unorm16_depth_format(pso::DxgiFormat guest_dxgi, uint8_t depth_wgpu_format) noexcept {
    if (depth_wgpu_format == static_cast<uint8_t>(pso::WgpuTextureFormat::Depth16Unorm)) {
        return true;
    }
    using D = pso::DxgiFormat;
    switch (guest_dxgi) {
        case D::D16_UNORM:
        case D::D16_UNORM_S8_UINT:
        case D::R16_UNORM_X8_TYPELESS:
        case D::R16_TYPELESS:
        case D::R16_UNORM:
            return true;
        default:
            return false;
    }
}

// True when the depth texture's guest depth plane is 32-bit IEEE float, even when WebGPU fell back
// to Depth24PlusStencil8 / Depth24Plus because `depth32float-stencil8` was not available.
inline bool is_float32_depth_format(pso::DxgiFormat guest_dxgi, uint8_t depth_wgpu_format) noexcept {
    using F = pso::WgpuTextureFormat;
    const F wf = static_cast<F>(depth_wgpu_format);
    if (wf == F::Depth32Float || wf == F::Depth32FloatStencil8) {
        return true;
    }
    using D = pso::DxgiFormat;
    switch (guest_dxgi) {
        case D::D32_FLOAT:
        case D::D32_FLOAT_S8X24_UINT:
        case D::R32G8X24_TYPELESS:
        case D::R32_FLOAT_X8X24_TYPELESS:
        case D::R32_TYPELESS:
        case D::R32_FLOAT:
            return true;
        default:
            return false;
    }
}

inline bool is_uint_depth_twin_format(uint8_t twin_format) noexcept {
    return twin_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint) ||
           twin_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R16Uint);
}

// Accepted colour-twin storage formats for a depth or stencil plane under `features`.
inline bool twin_storage_format_ok(uint8_t code, uint32_t features = 0, bool stencil = false) noexcept {
    using F = pso::WgpuTextureFormat;
    const F fmt = static_cast<F>(code);
    if (stencil) {
        if (fmt == F::R32Uint) {
            return true;
        }
        return fmt == F::R8Uint && (features & pso::WgpuFeature::TextureFormatsTier1) != 0;
    }
    if (fmt == F::R32Float || fmt == F::R32Uint) {
        return true;
    }
    return fmt == F::R16Uint && (features & pso::WgpuFeature::TextureFormatsTier1) != 0;
}

// Resolves a declared storage format for a depth/stencil twin. When `declared_storage_format` is 0
// (unset, e.g. conventional layouts or unreflected UAV bindings), defaults to the exact twin format:
// `R32Uint` for stencil planes, `R32Float` for all depth planes (UNORM and FLOAT depth UAVs in
// D3D12/RDNA2 are floating-point `RWTexture2D<unorm float>` / `RWTexture2D<float>`).
inline uint8_t resolve_depth_twin_storage_format(uint8_t declared_storage_format, bool stencil,
                                                 bool depth_unorm16 = false) noexcept {
    (void)depth_unorm16;
    if (declared_storage_format != 0u) {
        return declared_storage_format;
    }
    return static_cast<uint8_t>(stencil ? pso::WgpuTextureFormat::R32Uint
                                        : pso::WgpuTextureFormat::R32Float);
}

inline const char* depth_twin_wgsl_storage_format(uint8_t twin_format) noexcept {
    using F = pso::WgpuTextureFormat;
    switch (static_cast<F>(twin_format)) {
        case F::R16Uint:
            return "r16uint";
        case F::R32Uint:
            return "r32uint";
        default:
            return "r32float";
    }
}

// What the twin holds for a depth value `d`:
// - r32float: `d` directly (100% lossless for any depth format).
// - r32uint / r16uint backing a 16-bit unorm depth plane (Depth16Unorm or Xbox D16_UNORM_S8_UINT
//   promoted to Depth24PlusStencil8): integer `u32(round(clamp(d, 0.0, 1.0) * 65535.0))`.
// - r32uint backing a 24-bit unorm depth plane (D24_UNORM_S8_UINT / R24G8_TYPELESS on
//   Depth24Plus / Depth24PlusStencil8): integer `u32(round(clamp(d, 0.0, 1.0) * 16777215.0))`.
// - r32uint backing a 32-bit float depth plane (D32_FLOAT / D32_FLOAT_S8X24_UINT, including
//   Depth24PlusStencil8 fallback when depth32float-stencil8 is absent): `bitcast<u32>(d)`.
inline bool is_unorm24_depth_wgpu_format(uint8_t depth_format) noexcept {
    using F = pso::WgpuTextureFormat;
    const F fmt = static_cast<F>(depth_format);
    return fmt == F::Depth24Plus || fmt == F::Depth24PlusStencil8;
}

inline DepthTwinEncoding classify_depth_twin_encoding(pso::DxgiFormat guest_dxgi, uint8_t depth_wgpu_format) noexcept {
    if (is_unorm16_depth_format(guest_dxgi, depth_wgpu_format)) {
        return DepthTwinEncoding::Unorm16;
    }
    if (is_float32_depth_format(guest_dxgi, depth_wgpu_format)) {
        return DepthTwinEncoding::Float32;
    }
    if (is_unorm24_depth_wgpu_format(depth_wgpu_format)) {
        return DepthTwinEncoding::Unorm24;
    }
    return DepthTwinEncoding::Float32;
}

inline DepthTwinEncoding depth_twin_encoding_from_flags(uint8_t depth_format, uint8_t twin_format,
                                                        bool depth_unorm16) noexcept {
    if (depth_unorm16 || depth_format == static_cast<uint8_t>(pso::WgpuTextureFormat::Depth16Unorm) ||
        twin_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R16Uint)) {
        return DepthTwinEncoding::Unorm16;
    }
    if (is_unorm24_depth_wgpu_format(depth_format)) {
        return DepthTwinEncoding::Unorm24;
    }
    return DepthTwinEncoding::Float32;
}

inline std::string depth_twin_encode(uint8_t twin_format, DepthTwinEncoding encoding) {
    if (!is_uint_depth_twin_format(twin_format)) {
        return "d";
    }
    if (encoding == DepthTwinEncoding::Unorm16 ||
        twin_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R16Uint)) {
        return "u32(round(clamp(d, 0.0, 1.0) * 65535.0))";
    }
    if (encoding == DepthTwinEncoding::Unorm24) {
        return "u32(round(clamp(d, 0.0, 1.0) * 16777215.0))";
    }
    return "bitcast<u32>(d)";
}

inline std::string depth_twin_encode(uint8_t depth_format, uint8_t twin_format, bool depth_unorm16 = false) {
    return depth_twin_encode(twin_format, depth_twin_encoding_from_flags(depth_format, twin_format, depth_unorm16));
}

inline std::string depth_twin_in_wgsl(uint8_t twin_format, DepthTwinEncoding encoding) {
    const bool uint_twin = is_uint_depth_twin_format(twin_format);
    std::string s =
        "@group(0) @binding(0) var src: texture_depth_2d;\n"
        "@group(0) @binding(1) var dst: texture_storage_2d<FMT, write>;\n"
        "@compute @workgroup_size(8, 8, 1)\n"
        "fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "  if (any(id.xy >= textureDimensions(dst))) { return; }\n"
        "  let d = textureLoad(src, id.xy, 0);\n"
        "  textureStore(dst, id.xy, VEC(ENC, 0, 0, 0));\n"
        "}\n";
    const auto replace = [&](const char* what, const std::string& with) {
        s.replace(s.find(what), std::string(what).size(), with);
    };
    replace("FMT", depth_twin_wgsl_storage_format(twin_format));
    replace("VEC", uint_twin ? "vec4<u32>" : "vec4<f32>");
    replace("ENC", depth_twin_encode(twin_format, encoding));
    return s;
}

inline std::string depth_twin_in_wgsl(uint8_t depth_format, uint8_t twin_format, bool depth_unorm16 = false) {
    return depth_twin_in_wgsl(twin_format, depth_twin_encoding_from_flags(depth_format, twin_format, depth_unorm16));
}

inline std::string depth_twin_in_wgsl(uint8_t depth_format, uint8_t twin_format, pso::DxgiFormat guest_dxgi) {
    return depth_twin_in_wgsl(twin_format, classify_depth_twin_encoding(guest_dxgi, depth_format));
}

inline std::string depth_twin_out_wgsl(uint8_t twin_format, DepthTwinEncoding encoding) {
    const bool uint_twin = is_uint_depth_twin_format(twin_format);
    const bool unorm16 = encoding == DepthTwinEncoding::Unorm16 ||
                         twin_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R16Uint);
    std::string decode;
    if (!uint_twin) {
        decode = "v.x";
    } else if (unorm16) {
        // Match guest `f32(class_id) * (1.0 / 65535.0)` bit-for-bit (`0x37800080`) so 24-bit
        // unorm `depthCompare == equal` passes across all 65,536 16-bit class values.
        decode = "f32(v.x & 0xFFFFu) * bitcast<f32>(0x37800080u)";
    } else if (encoding == DepthTwinEncoding::Unorm24) {
        decode = "f32(v.x & 0xFFFFFFu) / 16777215.0";
    } else {
        decode = "bitcast<f32>(v.x)";
    }
    std::string s =
        "@group(0) @binding(0) var src: texture_2d<TY>;\n"
        "struct VsOut { @builtin(position) pos: vec4<f32> };\n"
        "struct FsOut { @builtin(frag_depth) depth: f32 };\n"
        "@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {\n"
        "  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n"
        "  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0));\n"
        "}\n"
        "@fragment fn fs_main(in: VsOut) -> FsOut {\n"
        "  let v = textureLoad(src, vec2<i32>(in.pos.xy), 0);\n"
        "  return FsOut(clamp(DEC, 0.0, 1.0));\n"
        "}\n";
    s.replace(s.find("TY"), 2, uint_twin ? "u32" : "f32");
    s.replace(s.find("DEC"), 3, decode);
    return s;
}

inline std::string depth_twin_out_wgsl(uint8_t depth_format, uint8_t twin_format, bool depth_unorm16 = false) {
    return depth_twin_out_wgsl(twin_format, depth_twin_encoding_from_flags(depth_format, twin_format, depth_unorm16));
}

inline std::string depth_twin_out_wgsl(uint8_t depth_format, uint8_t twin_format, pso::DxgiFormat guest_dxgi) {
    return depth_twin_out_wgsl(twin_format, classify_depth_twin_encoding(guest_dxgi, depth_format));
}

// Backlog 35, stencil plane: unsigned-integer storage twin (r32uint, or r8uint with tier1).
inline std::string stencil_twin_in_wgsl(uint8_t twin_format) {
    const bool r8 = twin_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R8Uint);
    std::string s =
        "@group(0) @binding(0) var src: texture_2d<u32>;\n"
        "@group(0) @binding(1) var dst: texture_storage_2d<FMT, write>;\n"
        "@compute @workgroup_size(8, 8, 1)\n"
        "fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "  if (any(id.xy >= textureDimensions(dst))) { return; }\n"
        "  let s = textureLoad(src, id.xy, 0).x & 0xFFu;\n"
        "  textureStore(dst, id.xy, vec4<u32>(s, 0u, 0u, 0u));\n"
        "}\n";
    s.replace(s.find("FMT"), 3, r8 ? "r8uint" : "r32uint");
    return s;
}

// One shader per stencil bit: discards texels whose twin value has the bit clear.
inline std::string stencil_twin_out_wgsl(uint32_t bit) {
    std::string s =
        "@group(0) @binding(0) var src: texture_2d<u32>;\n"
        "struct VsOut { @builtin(position) pos: vec4<f32> };\n"
        "@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {\n"
        "  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n"
        "  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0));\n"
        "}\n"
        "@fragment fn fs_main(in: VsOut) {\n"
        "  let v = textureLoad(src, vec2<i32>(in.pos.xy), 0).x;\n"
        "  if ((v & BITu) == 0u) { discard; }\n"
        "}\n";
    s.replace(s.find("BIT"), 3, std::to_string(1u << bit));
    return s;
}

// Resolves depth/stencil twin parameters for a direct compute UAV storage redirect.
// Defaults `layout.storage_format == 0` (unset) to `R32Uint` (stencil / unorm16 depth) or `R32Float`
// (depth) instead of rejecting the redirect and triggering `drop_null_storage_dispatch`.
struct DepthTwinRedirectPlan {
    bool supported = false;
    bool stencil = false;
    bool depth_unorm16 = false;
    DepthTwinEncoding encoding = DepthTwinEncoding::Float32;
    uint8_t depth_format = 0;
    uint8_t storage_format = 0;
    uint8_t dimension = 0;
    uint32_t mip = 0;
    uint32_t base_layer = 0;
    uint32_t layer_count = 1;
    uint32_t extent[3] = {1, 1, 1};
};

inline DepthTwinRedirectPlan plan_depth_twin_redirect(const GpuBindGroupLayoutEntry& layout,
                                                      pso::DxgiFormat guest_dxgi,
                                                      pso::WgpuTextureFormat created_format,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      uint32_t depth_or_array_size,
                                                      uint32_t mip_levels,
                                                      uint32_t sample_count,
                                                      GpuTextureDimension dimension,
                                                      const GpuTextureViewDesc& view,
                                                      uint32_t features) noexcept {
    using D = GpuTextureViewDimension;
    DepthTwinRedirectPlan p{};
    const D dim = layout.view_dimension == static_cast<uint8_t>(D::Undefined) ? D::Dim2D
                                                                              : static_cast<D>(layout.view_dimension);
    p.stencil = view.aspect == static_cast<uint8_t>(GpuTextureAspect::StencilOnly);
    if (layout.visibility == 0u || (layout.visibility & ~GpuShaderStageBits::Compute) != 0u ||
        sample_count > 1u || dimension != GpuTextureDimension::Dim2D ||
        (dim != D::Dim2D && dim != D::Dim2DArray) || view.base_mip_level >= std::max(mip_levels, 1u)) {
        return p;
    }
    const pso::TextureFormatMapping dm = pso::map_texture_format(guest_dxgi, pso::FormatUsage::DepthStencil, features);
    p.depth_format = dm.supported() ? static_cast<uint8_t>(dm.format) : 0u;
    if (p.depth_format == 0u && created_format != pso::WgpuTextureFormat::Undefined) {
        p.depth_format = static_cast<uint8_t>(created_format);
    }
    const bool aspect_ok = p.stencil ? pso::has_stencil_aspect(static_cast<pso::WgpuTextureFormat>(p.depth_format))
                                     : pso::has_depth_aspect(static_cast<pso::WgpuTextureFormat>(p.depth_format));
    if (!aspect_ok) {
        return p;
    }
    p.encoding = classify_depth_twin_encoding(guest_dxgi, p.depth_format);
    p.depth_unorm16 = !p.stencil && p.encoding == DepthTwinEncoding::Unorm16;
    p.storage_format = resolve_depth_twin_storage_format(layout.storage_format, p.stencil, p.depth_unorm16);
    if (!twin_storage_format_ok(p.storage_format, features, p.stencil)) {
        return p;
    }
    const uint32_t layers = std::max(depth_or_array_size, 1u);
    if (view.base_array_layer >= layers) {
        return p;
    }
    const uint32_t avail = layers - view.base_array_layer;
    const uint32_t layer_count =
        dim == D::Dim2DArray ? (view.array_layer_count != 0u ? std::min(view.array_layer_count, avail) : avail) : 1u;
    if (layer_count == 0u) {
        return p;
    }
    p.dimension = static_cast<uint8_t>(dim);
    p.mip = view.base_mip_level;
    p.base_layer = view.base_array_layer;
    p.layer_count = layer_count;
    p.extent[0] = std::max(1u, width >> std::min(p.mip, 31u));
    p.extent[1] = std::max(1u, height >> std::min(p.mip, 31u));
    p.extent[2] = layer_count;
    p.supported = true;
    return p;
}

// Ensures WebGPU `TextureBinding` usage is preserved on `CreateTexture2` packets that the bridge's
// internal depth-twin copy-in, MSAA resolve, or shader texture-copy passes must sample — even when
// the guest set `D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE`.
inline bool ensure_internal_texture_binding_usage(GpuCreateTexture2Payload* payload) noexcept {
    if (payload == nullptr || (payload->usage_flags & GpuTextureUsage::TextureBinding) != 0u) {
        return false;
    }
    const auto fmt = static_cast<pso::WgpuTextureFormat>(payload->format);
    const bool is_depth_or_stencil = pso::has_depth_aspect(fmt) || pso::has_stencil_aspect(fmt);
    const bool is_multisampled = payload->sample_count > 1u;
    if (!is_depth_or_stencil && !is_multisampled) {
        return false;
    }
    payload->usage_flags |= GpuTextureUsage::TextureBinding;
    return true;
}

inline bool ensure_internal_texture_binding_usage_packet(uint8_t* bytes, size_t size) noexcept {
    if (bytes == nullptr || size < sizeof(GpuPacketHeader) + sizeof(GpuCreateTexture2Payload)) {
        return false;
    }
    GpuPacketHeader hdr{};
    std::memcpy(&hdr, bytes, sizeof(hdr));
    if (hdr.opcode != static_cast<uint16_t>(GpuOpcode::CreateTexture2) ||
        hdr.payload_bytes < sizeof(GpuCreateTexture2Payload)) {
        return false;
    }
    GpuCreateTexture2Payload payload{};
    std::memcpy(&payload, bytes + sizeof(GpuPacketHeader), sizeof(payload));
    if (!ensure_internal_texture_binding_usage(&payload)) {
        return false;
    }
    std::memcpy(bytes + sizeof(GpuPacketHeader), &payload, sizeof(payload));
    return true;
}

// Resolves depth/stencil twin parameters for an st_spill UAV slot over a depth texture.
struct StSpillDepthTwinPlan {
    bool supported = false;
    bool stencil = false;
    bool depth_unorm16 = false;
    DepthTwinEncoding encoding = DepthTwinEncoding::Float32;
    uint8_t depth_format = 0;
    uint8_t twin_format = 0;
};

inline StSpillDepthTwinPlan plan_st_spill_depth_twin(pso::DxgiFormat guest_dxgi,
                                                     pso::WgpuTextureFormat created_format,
                                                     uint8_t view_aspect,
                                                     uint8_t declared_storage_format,
                                                     bool tex_3d,
                                                     uint32_t features) noexcept {
    StSpillDepthTwinPlan p{};
    p.stencil = view_aspect == static_cast<uint8_t>(GpuTextureAspect::StencilOnly);
    const pso::TextureFormatMapping dm = pso::map_texture_format(guest_dxgi, pso::FormatUsage::DepthStencil, features);
    p.depth_format = dm.supported() ? static_cast<uint8_t>(dm.format) : 0u;
    if (p.depth_format == 0 && created_format != pso::WgpuTextureFormat::Undefined) {
        p.depth_format = static_cast<uint8_t>(created_format);
    }
    p.encoding = classify_depth_twin_encoding(guest_dxgi, p.depth_format);
    p.depth_unorm16 = !p.stencil && p.encoding == DepthTwinEncoding::Unorm16;
    p.twin_format = resolve_depth_twin_storage_format(declared_storage_format, p.stencil, p.depth_unorm16);
    const bool aspect_ok = p.stencil ? pso::has_stencil_aspect(static_cast<pso::WgpuTextureFormat>(p.depth_format))
                                     : pso::has_depth_aspect(static_cast<pso::WgpuTextureFormat>(p.depth_format));
    p.supported = !tex_3d && aspect_ok && twin_storage_format_ok(p.twin_format, features, p.stencil);
    return p;
}

// Recommended WebGPU storage format hint for a mismatched or untwinned storage texture binding.
inline uint8_t recommended_storage_hint_format(pso::DxgiFormat guest_dxgi,
                                               uint8_t wgpu_format,
                                               bool depth_texture,
                                               bool stencil_aspect) noexcept {
    using F = pso::WgpuTextureFormat;
    if (depth_texture) {
        if (stencil_aspect) {
            return static_cast<uint8_t>(F::R32Uint);
        }
        return static_cast<uint8_t>(F::R32Float);
    }
    const F wf = static_cast<F>(wgpu_format);
    if (wf == F::Rgba8UnormSrgb) {
        return static_cast<uint8_t>(F::Rgba8Unorm);
    }
    if (wf == F::Bgra8UnormSrgb) {
        return static_cast<uint8_t>(F::Bgra8Unorm);
    }
    if (const uint8_t int_twin = preferred_int_storage_intermediate_format(wgpu_format); int_twin != 0) {
        return int_twin;
    }
    // Map non-core HDR / wide / snorm float formats to their lossless core WebGPU storage format
    // (Rgba16Float / Rgba8Snorm); keep core formats and Bgra8Unorm verbatim.
    switch (wf) {
        case F::Rg11b10Ufloat:
        case F::R16Float:
        case F::Rg16Float:
        case F::Rgb10a2Unorm:
        case F::R16Unorm:
        case F::Rg16Unorm:
        case F::Rgba16Unorm:
        case F::R16Snorm:
        case F::Rg16Snorm:
        case F::Rgba16Snorm:
            return static_cast<uint8_t>(F::Rgba16Float);
        case F::R8Snorm:
        case F::Rg8Snorm:
            return static_cast<uint8_t>(F::Rgba8Snorm);
        default:
            return wgpu_format;
    }
}

inline uint64_t resolve_stage_shader_hash(uint32_t visibility,
                                          bool is_compute_bind_point,
                                          uint64_t active_cs,
                                          uint64_t compute_pso_cs,
                                          uint64_t ps_hash,
                                          uint64_t vs_hash) noexcept {
    const uint64_t cs = active_cs != 0 ? active_cs : compute_pso_cs;
    if ((visibility & GpuShaderStageBits::Compute) != 0) return cs;
    if ((visibility & GpuShaderStageBits::Fragment) != 0) return ps_hash;
    if ((visibility & GpuShaderStageBits::Vertex) != 0) return vs_hash;
    if (is_compute_bind_point) return cs;
    return ps_hash != 0 ? ps_hash : vs_hash;
}

// Convenience recorder for storage-format mismatch / untwinned-depth hints.
inline void record_storage_format_hint(StorageFormatHintKind kind,
                                       uint64_t shader_hash,
                                       uint32_t stage_visibility,
                                       uint32_t group_index,
                                       uint32_t binding,
                                       pso::DxgiFormat guest_dxgi,
                                       uint8_t wgpu_format,
                                       uint8_t declared_storage_format,
                                       bool depth_texture,
                                       bool stencil_aspect) {
    StorageFormatHint h{};
    h.shader_hash = shader_hash;
    h.stage = static_cast<uint8_t>(stage_visibility & 0xFFu);
    h.group = static_cast<uint8_t>(group_index & 0xFFu);
    h.binding = binding;
    h.guest_dxgi = static_cast<uint32_t>(guest_dxgi);
    h.wgpu_format = wgpu_format;
    h.declared_storage_format = declared_storage_format;
    h.recommended_storage_format =
        recommended_storage_hint_format(guest_dxgi, wgpu_format, depth_texture, stencil_aspect);
    h.kind = kind;
    h.hits = 1;
    note_storage_format_hint(h);
}

inline void maybe_record_lossy_float_storage_hint(uint64_t shader_hash,
                                                  uint32_t stage_visibility,
                                                  uint32_t group_index,
                                                  uint32_t binding,
                                                  pso::DxgiFormat guest_dxgi,
                                                  uint8_t target_format,
                                                  uint8_t inter_format) {
    if (!is_lossy_float_storage_redirect(target_format, inter_format)) {
        return;
    }
    record_storage_format_hint(StorageFormatHintKind::FormatMismatch, shader_hash, stage_visibility, group_index,
                               binding, guest_dxgi, target_format, inter_format, false, false);
}

}  // namespace playgta6::gpu::bridge
