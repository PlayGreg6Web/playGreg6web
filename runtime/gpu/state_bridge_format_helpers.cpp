// Pure WebGPU pipeline-key sanitization, texture/view format resolution, and D3D12->WebGPU
// sampler conversion helpers declared in runtime/gpu/state_bridge.h.
// Extracted from state_bridge.cpp to keep state_bridge.cpp within its file line budget.

#include "gpu/state_bridge.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace playgta6::gpu::bridge {

namespace {

bool is_dual_source_factor_code(uint8_t f) noexcept {
    using W = pso::WgpuBlendFactor;
    return f == static_cast<uint8_t>(W::Src1) || f == static_cast<uint8_t>(W::OneMinusSrc1) ||
           f == static_cast<uint8_t>(W::Src1Alpha) || f == static_cast<uint8_t>(W::OneMinusSrc1Alpha);
}

uint8_t downgrade_dual_source_factor_code(uint8_t f) noexcept {
    using W = pso::WgpuBlendFactor;
    switch (static_cast<W>(f)) {
    case W::Src1: return static_cast<uint8_t>(W::Src);
    case W::OneMinusSrc1: return static_cast<uint8_t>(W::OneMinusSrc);
    case W::Src1Alpha: return static_cast<uint8_t>(W::SrcAlpha);
    case W::OneMinusSrc1Alpha: return static_cast<uint8_t>(W::OneMinusSrcAlpha);
    default: return f;
    }
}

GpuAddressMode to_address_mode(uint32_t d3d12_mode, bool* exact) noexcept {
    switch (d3d12_mode) {
    case 1: return GpuAddressMode::Repeat;        // WRAP
    case 2: return GpuAddressMode::MirrorRepeat;  // MIRROR
    case 3: return GpuAddressMode::ClampToEdge;   // CLAMP
    case 4:                                       // BORDER: no border colors in WebGPU
        *exact = false;
        return GpuAddressMode::ClampToEdge;
    case 5:  // MIRROR_ONCE
        *exact = false;
        return GpuAddressMode::MirrorRepeat;
    default:
        *exact = false;
        return GpuAddressMode::ClampToEdge;
    }
}

}  // namespace

bool sanitize_render_pipeline_key(GpuRenderPipelineKey* key, uint32_t features) noexcept {
    if (key == nullptr) {
        return false;
    }
    const GpuRenderPipelineKey before = *key;

    if (key->color_target_count > kGpuMaxColorAttachments) {
        key->color_target_count = kGpuMaxColorAttachments;
    }
    constexpr GpuBlendComponentKey kDefaultBlend{
        static_cast<uint8_t>(pso::WgpuBlendOperation::Add),
        static_cast<uint8_t>(pso::WgpuBlendFactor::One),
        static_cast<uint8_t>(pso::WgpuBlendFactor::Zero),
        0,
    };
    const bool dual_source_ok = (features & pso::WgpuFeature::DualSourceBlending) != 0;
    for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i) {
        GpuColorTargetKey& ct = key->color_targets[i];
        if (i >= key->color_target_count || ct.format == 0 ||
            ct.format >= static_cast<uint8_t>(pso::WgpuTextureFormat::Count)) {
            ct = GpuColorTargetKey{};
            continue;
        }
        ct.write_mask &= 0xFu;
        ct.reserved = 0;
        const auto fmt = static_cast<pso::WgpuTextureFormat>(ct.format);
        if (ct.blend_enabled != 0) {
            if (!pso::is_blendable(fmt, features)) {
                ct.blend_enabled = 0;
            } else {
                ct.blend_enabled = 1;
                auto clean_comp = [&](GpuBlendComponentKey& c) {
                    c.reserved = 0;
                    if (!dual_source_ok) {
                        if (is_dual_source_factor_code(c.src_factor)) {
                            c.src_factor = downgrade_dual_source_factor_code(c.src_factor);
                        }
                        if (is_dual_source_factor_code(c.dst_factor)) {
                            c.dst_factor = downgrade_dual_source_factor_code(c.dst_factor);
                        }
                    }
                    if (c.operation == static_cast<uint8_t>(pso::WgpuBlendOperation::Min) ||
                        c.operation == static_cast<uint8_t>(pso::WgpuBlendOperation::Max)) {
                        c.src_factor = static_cast<uint8_t>(pso::WgpuBlendFactor::One);
                        c.dst_factor = static_cast<uint8_t>(pso::WgpuBlendFactor::One);
                    }
                };
                clean_comp(ct.color);
                clean_comp(ct.alpha);
            }
        }
        if (ct.blend_enabled == 0) {
            ct.color = kDefaultBlend;
            ct.alpha = kDefaultBlend;
        }
    }

    // Primitive topology & stripIndexFormat rules.
    const auto topo = static_cast<pso::WgpuPrimitiveTopology>(key->primitive.topology);
    const bool strip = is_strip_topology(topo);
    const bool triangle = topo == pso::WgpuPrimitiveTopology::TriangleList ||
                          topo == pso::WgpuPrimitiveTopology::TriangleStrip;
    if (!strip) {
        key->primitive.strip_index_format = static_cast<uint8_t>(pso::WgpuIndexFormat::Undefined);
    } else if (key->primitive.strip_index_format > static_cast<uint8_t>(pso::WgpuIndexFormat::Uint32)) {
        key->primitive.strip_index_format = static_cast<uint8_t>(pso::WgpuIndexFormat::Undefined);
    }
    key->primitive.reserved[0] = 0;
    key->primitive.reserved[1] = 0;
    key->primitive.reserved[2] = 0;

    // Depth-stencil & depth-bias rules.
    GpuDepthStencilKey& ds = key->depth_stencil;
    if (ds.format == 0 || ds.format >= static_cast<uint8_t>(pso::WgpuTextureFormat::Count)) {
        ds = GpuDepthStencilKey{};
    } else {
        const auto ds_fmt = static_cast<pso::WgpuTextureFormat>(ds.format);
        const bool has_depth = pso::has_depth_aspect(ds_fmt);
        const bool has_stencil = pso::has_stencil_aspect(ds_fmt);
        ds.reserved = 0;
        if (!has_depth) {
            ds.depth_write_enabled = 0;
            ds.depth_compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
        } else {
            ds.depth_write_enabled = ds.depth_write_enabled != 0 ? 1 : 0;
            if (ds.depth_compare == 0 || ds.depth_compare >= static_cast<uint8_t>(pso::WgpuCompareFunction::Count)) {
                ds.depth_compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
            }
        }
        constexpr GpuStencilFaceKey kDefaultStencil{
            static_cast<uint8_t>(pso::WgpuCompareFunction::Always),
            static_cast<uint8_t>(pso::WgpuStencilOperation::Keep),
            static_cast<uint8_t>(pso::WgpuStencilOperation::Keep),
            static_cast<uint8_t>(pso::WgpuStencilOperation::Keep),
        };
        if (!has_stencil) {
            ds.stencil_front = kDefaultStencil;
            ds.stencil_back = kDefaultStencil;
            ds.stencil_read_mask = 0;
            ds.stencil_write_mask = 0;
        } else {
            if (ds.stencil_front.compare == 0 ||
                ds.stencil_front.compare >= static_cast<uint8_t>(pso::WgpuCompareFunction::Count)) {
                ds.stencil_front.compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
            }
            if (ds.stencil_back.compare == 0 ||
                ds.stencil_back.compare >= static_cast<uint8_t>(pso::WgpuCompareFunction::Count)) {
                ds.stencil_back.compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
            }
        }
        float slope = 0.0f;
        float clamp = 0.0f;
        std::memcpy(&slope, &ds.depth_bias_slope_scale_bits, sizeof(slope));
        std::memcpy(&clamp, &ds.depth_bias_clamp_bits, sizeof(clamp));
        ds.depth_bias_slope_scale_bits = sanitize_depth_bias_bits(slope);
        ds.depth_bias_clamp_bits = sanitize_depth_bias_bits(clamp);

        const bool depth_used =
            has_depth && (ds.depth_write_enabled != 0 ||
                          ds.depth_compare != static_cast<uint8_t>(pso::WgpuCompareFunction::Always));
        if (!depth_used || !triangle) {
            ds.depth_bias = 0;
            ds.depth_bias_slope_scale_bits = 0;
            ds.depth_bias_clamp_bits = 0;
        }
    }
    key->reserved = 0;
    return std::memcmp(&before, key, sizeof(GpuRenderPipelineKey)) != 0;
}

CompatibleViewFormats compatible_view_formats(pso::WgpuTextureFormat format) noexcept {
    CompatibleViewFormats out{};
    const pso::WgpuTextureFormat sibling = pso::srgb_sibling(format);
    if (sibling != pso::WgpuTextureFormat::Undefined) {
        out.formats[0] = sibling;
        out.count = 1;
    }
    return out;
}

CompatibleViewFormats compatible_view_formats_for_dxgi(pso::DxgiFormat dxgi_format,
                                                       pso::FormatUsage usage,
                                                       uint32_t features) noexcept {
    const pso::TextureFormatMapping m = pso::map_texture_format(dxgi_format, usage, features);
    if (!m.supported()) {
        return CompatibleViewFormats{};
    }
    return compatible_view_formats(m.format);
}

bool is_compatible_view_format(pso::WgpuTextureFormat texture_format, pso::WgpuTextureFormat view_format) noexcept {
    if (view_format == pso::WgpuTextureFormat::Undefined) {
        return true;
    }
    if (texture_format == pso::WgpuTextureFormat::Undefined) {
        return false;
    }
    if (texture_format == view_format) {
        return true;
    }
    return pso::srgb_sibling(texture_format) == view_format;
}

bool is_srgb_format(pso::WgpuTextureFormat format) noexcept {
    return (pso::texture_format_info(format).caps & pso::TextureFormatCaps::Srgb) != 0;
}

bool is_hdr_color_format(pso::DxgiFormat format) noexcept {
    using D = pso::DxgiFormat;
    switch (format) {
    case D::R16G16B16A16_FLOAT:
    case D::R16G16B16A16_TYPELESS:
    case D::R11G11B10_FLOAT:
    case D::R10G10B10A2_UNORM:
    case D::R10G10B10A2_TYPELESS:
    case D::R32G32B32A32_FLOAT:
    case D::R32G32B32A32_TYPELESS:
    case D::R32G32_FLOAT:
    case D::R32_FLOAT:
    case D::R16G16_FLOAT:
    case D::R16_FLOAT:
    case D::R9G9B9E5_SHAREDEXP:
    case D::R10G10B10_7E3_A2_FLOAT:
    case D::R10G10B10_6E4_A2_FLOAT:
    case D::BC6H_UF16:
    case D::BC6H_SF16:
    case D::BC6H_TYPELESS:
        return true;
    default:
        return false;
    }
}

bool is_depth_stencil_dxgi_format(pso::DxgiFormat format) noexcept {
    using D = pso::DxgiFormat;
    switch (format) {
    case D::D32_FLOAT_S8X24_UINT:
    case D::R32G8X24_TYPELESS:
    case D::R32_FLOAT_X8X24_TYPELESS:
    case D::X32_TYPELESS_G8X24_UINT:
    case D::D32_FLOAT:
    case D::D24_UNORM_S8_UINT:
    case D::R24G8_TYPELESS:
    case D::R24_UNORM_X8_TYPELESS:
    case D::X24_TYPELESS_G8_UINT:
    case D::D16_UNORM:
    case D::D16_UNORM_S8_UINT:
    case D::R16_UNORM_X8_TYPELESS:
    case D::X16_TYPELESS_G8_UINT:
        return true;
    default:
        return false;
    }
}

ResolvedViewFormat resolve_sampled_view_format(pso::DxgiFormat texture_dxgi,
                                               pso::DxgiFormat view_dxgi,
                                               bool sampled_only,
                                               uint32_t features,
                                               bool is_depth_resource) noexcept {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    using A = pso::WgpuTextureAspect;
    ResolvedViewFormat out{};

    const bool explicit_depth_tex = is_depth_stencil_dxgi_format(texture_dxgi);
    const bool typeless_depth_tex =
        is_depth_resource && (texture_dxgi == D::R32_TYPELESS || texture_dxgi == D::R16_TYPELESS);
    const bool depth_tex = explicit_depth_tex || typeless_depth_tex ||
                           ((texture_dxgi == D::R32_TYPELESS && view_dxgi == D::D32_FLOAT) ||
                            (texture_dxgi == D::R16_TYPELESS && view_dxgi == D::D16_UNORM));

    if (depth_tex) {
        const pso::TextureFormatMapping dm =
            pso::map_texture_format(texture_dxgi, pso::FormatUsage::DepthStencil, features);
        if (dm.supported()) {
            out.format = dm.format;
            out.depth_sibling = true;
            const bool stencil_req = view_dxgi == D::X24_TYPELESS_G8_UINT ||
                                     view_dxgi == D::X32_TYPELESS_G8X24_UINT ||
                                     view_dxgi == D::X16_TYPELESS_G8_UINT;
            if (stencil_req && pso::has_stencil_aspect(dm.format)) {
                out.aspect = A::StencilOnly;
            } else if (pso::has_depth_aspect(dm.format)) {
                out.aspect = A::DepthOnly;
            } else if (pso::has_stencil_aspect(dm.format)) {
                out.aspect = A::StencilOnly;
            }
            return out;
        }
    }

    const pso::FormatUsage usage = sampled_only ? pso::FormatUsage::SampledOnly : pso::FormatUsage::Sampled;
    const pso::TextureFormatMapping tex_map =
        texture_dxgi != D::UNKNOWN ? pso::map_texture_format(texture_dxgi, usage, features)
                                   : pso::TextureFormatMapping{};

    if (view_dxgi == D::UNKNOWN) {
        out.format = F::Undefined;  // default view uses the texture's own format
        out.aspect = tex_map.aspect;
        return out;
    }

    if (texture_dxgi == D::A8_UNORM && view_dxgi != D::A8_UNORM) {
        // A8_UNORM is promoted to rgba8unorm (0, 0, 0, a) and cannot be sRGB-aliased or reinterpreted.
        out.format = tex_map.format;
        out.aspect = tex_map.aspect;
        out.fallback_to_base = true;
        return out;
    }
    const pso::TextureFormatMapping view_map = pso::map_texture_format(view_dxgi, usage, features);
    if (!tex_map.supported()) {
        out.format = view_map.format;
        out.aspect = view_map.aspect;
        return out;
    }
    if (!view_map.supported()) {
        out.format = tex_map.format;
        out.aspect = tex_map.aspect;
        out.fallback_to_base = true;
        return out;
    }
    if (view_map.format == tex_map.format) {
        out.format = view_map.format;
        out.aspect = view_map.aspect;
        return out;
    }
    if (is_compatible_view_format(tex_map.format, view_map.format)) {
        out.format = view_map.format;
        out.aspect = A::All;
        out.srgb_aliased = true;
        return out;
    }
    // Xbox R32_UINT / R32_TYPELESS texture sampled as R9G9B9E5_SHAREDEXP: preserve Rgb9e5Ufloat on
    // the view descriptor so the executor can maintain a lossless rgba16float reinterpret twin.
    if ((texture_dxgi == D::R32_UINT || texture_dxgi == D::R32_TYPELESS) &&
        view_dxgi == D::R9G9B9E5_SHAREDEXP) {
        out.format = F::Rgb9e5Ufloat;
        out.aspect = A::All;
        return out;
    }
    // WebGPU rejects cross-type view format reinterpretation (e.g. rgba8unorm texture viewed as
    // rgba8uint): fall back cleanly to the texture's base format.
    out.format = tex_map.format;
    out.aspect = tex_map.aspect;
    out.fallback_to_base = true;
    return out;
}

GpuTextureViewDimension to_view_dimension(uint32_t dim, bool* supported) noexcept {
    namespace V = d3d::ViewDimension;
    *supported = true;
    switch (dim) {
    case V::Unknown: return GpuTextureViewDimension::Undefined;
    case V::Texture1D: return GpuTextureViewDimension::Dim1D;
    case V::Texture2D:
    case V::Texture2DMs: return GpuTextureViewDimension::Dim2D;
    case V::Texture2DArray: return GpuTextureViewDimension::Dim2DArray;
    case V::Texture3D: return GpuTextureViewDimension::Dim3D;
    case V::TextureCube: return GpuTextureViewDimension::Cube;
    case V::TextureCubeArray: return GpuTextureViewDimension::CubeArray;
    default:  // 1D arrays and multisampled arrays have no WebGPU view dimension
        *supported = false;
        return GpuTextureViewDimension::Undefined;
    }
}

GpuCreateSampler2Payload to_sampler_payload(const d3d::SamplerDesc& desc, bool* exact) noexcept {
    bool ok = true;
    GpuCreateSampler2Payload p{};
    p.address_u = static_cast<uint8_t>(to_address_mode(desc.address_u, &ok));
    p.address_v = static_cast<uint8_t>(to_address_mode(desc.address_v, &ok));
    p.address_w = static_cast<uint8_t>(to_address_mode(desc.address_w, &ok));
    // D3D12_FILTER: mip = bits 0..1, mag = bits 2..3, min = bits 4..5, anisotropic = 0x40,
    // reduction = bits 7..8 (0 standard, 1 comparison, 2 minimum, 3 maximum).
    const uint32_t f = desc.filter;
    const bool anisotropic = (f & 0x40u) != 0;
    const uint32_t reduction = (f >> 7) & 0x3u;
    p.mipmap_filter = static_cast<uint8_t>(anisotropic ? 1u : (f & 0x1u));
    p.mag_filter = static_cast<uint8_t>(anisotropic ? 1u : ((f >> 2) & 0x1u));
    p.min_filter = static_cast<uint8_t>(anisotropic ? 1u : ((f >> 4) & 0x1u));
    p.max_anisotropy = static_cast<uint16_t>(anisotropic ? std::clamp<uint32_t>(desc.max_anisotropy, 1u, 16u) : 1u);
    if (reduction == 1) {
        const auto cmp = pso::map_compare_function(static_cast<pso::D3D12ComparisonFunc>(desc.comparison_func));
        p.compare = static_cast<uint8_t>(cmp ? *cmp : pso::WgpuCompareFunction::Never);
        ok = ok && cmp.has_value();
    } else if (reduction != 0) {
        ok = false;  // min/max reduction filters have no WebGPU equivalent
    }
    if (desc.mip_lod_bias != 0.0f) {
        ok = false;
    }
    const float lod_min = std::isfinite(desc.min_lod) ? std::clamp(desc.min_lod, 0.0f, 32.0f) : 0.0f;
    const float lod_max = std::isfinite(desc.max_lod) ? std::clamp(desc.max_lod, lod_min, 32.0f) : 32.0f;
    p.lod_min_clamp = lod_min == 0.0f ? 0.0f : lod_min;
    const float lod_max_out = std::max(p.lod_min_clamp, lod_max);
    p.lod_max_clamp = lod_max_out == 0.0f ? 0.0f : lod_max_out;
    if (exact != nullptr) {
        *exact = ok;
    }
    return p;
}

d3d::SamplerDesc sampler_for_binding(const d3d::SamplerDesc& desc, uint8_t layout_sampler_type, bool* changed) noexcept {
    d3d::SamplerDesc out = desc;
    const bool want_comparison = layout_sampler_type == static_cast<uint8_t>(GpuSamplerBindingType::Comparison);
    const bool comparison = ((desc.filter >> 7) & 0x3u) == 1u;
    bool modified = false;
    if (comparison && !want_comparison) {
        out.filter &= ~(0x3u << 7);
        modified = true;
    } else if (want_comparison && !comparison) {
        out.filter = (out.filter & ~(0x3u << 7)) | (1u << 7);
        if (out.comparison_func == 0) {
            out.comparison_func = 1u;  // D3D12_COMPARISON_FUNC_NEVER (exact GFX10 depth_compare_func == 0)
        }
        modified = true;
    }
    if (changed != nullptr) {
        *changed = modified;
    }
    return out;
}

}  // namespace playgta6::gpu::bridge
