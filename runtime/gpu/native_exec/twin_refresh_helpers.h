// Helper pipelines and refresh routines for extended lossless texture twins in native_exec:
//   - Extended float/BC/uint/sint/MSAA -> Depth32Float twins (refresh_float_depth_twin_any)
//   - MSAA depth/stencil -> single-sample depth_twin copy pipelines (depth_ms_copy_pipeline_for)
//   - Cross-type norm16 SRV -> filterable float twins (kNorm16ConvertTag)
//   - Stencil plane -> float/sint/depth twins (kStencilConvertTag)
//   - 2D (<6 layers or non-square) -> 6-layer square Cube / CubeArray twins (kCubeTwinTag)
// Kept in an executor-keyed cache (same pattern as cube_array_pack.h) so native_executor_impl.h
// and native_executor_types.h remain untouched and native_exec_resources.cpp stays within budget.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "gpu/native_exec/native_executor_encoder.h"

namespace playgta6::gpu::native_exec {

struct TwinHelperCache {
    const void* device_ptr = nullptr;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> float_depth_pipes;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> depth_ms_pipes;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> norm16_conv_pipes;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> stencil_conv_pipes;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> cube_blit_pipes;
    wgpu::RenderPipeline cube_rgb9e5_pipe;
    std::unordered_map<uint64_t, uint32_t> cube_base_layers;
    std::unordered_map<uint64_t, uint8_t> cube_modes;  // 0=auto, 1=rgb9e5, 2=force_render_blit

    void sync_device(const wgpu::Device& device) {
        const void* ptr = device.Get();
        if (device_ptr == ptr) return;
        device_ptr = ptr;
        float_depth_pipes.clear();
        depth_ms_pipes.clear();
        norm16_conv_pipes.clear();
        stencil_conv_pipes.clear();
        cube_blit_pipes.clear();
        cube_rgb9e5_pipe = nullptr;
        cube_base_layers.clear();
        cube_modes.clear();
    }

    static uint64_t cube_key(uint32_t tex_id, uint8_t tagged_fmt) {
        return (uint64_t{tex_id} << 8) | tagged_fmt;
    }

    void note_cube_meta(uint32_t tex_id, uint8_t tagged_fmt, uint32_t base_layer, uint8_t mode) {
        const uint64_t k = cube_key(tex_id, tagged_fmt);
        if (base_layer != 0) {
            if (cube_base_layers.size() >= 1024 && !cube_base_layers.count(k)) cube_base_layers.clear();
            cube_base_layers[k] = base_layer;
        }
        if (mode != 0) {
            if (cube_modes.size() >= 1024 && !cube_modes.count(k)) cube_modes.clear();
            cube_modes[k] = mode;
        }
    }

    uint32_t cube_base_layer(uint32_t tex_id, uint8_t tagged_fmt) const {
        auto it = cube_base_layers.find(cube_key(tex_id, tagged_fmt));
        return it != cube_base_layers.end() ? it->second : 0u;
    }

    uint8_t cube_mode(uint32_t tex_id, uint8_t tagged_fmt) const {
        auto it = cube_modes.find(cube_key(tex_id, tagged_fmt));
        return it != cube_modes.end() ? it->second : 0u;
    }
};

inline TwinHelperCache& twin_helpers_for(const void* impl_key) {
    static constexpr size_t kMaxExecutors = 8;
    static std::mutex mu;
    static std::unordered_map<const void*, std::unique_ptr<TwinHelperCache>> map;
    std::lock_guard<std::mutex> lock(mu);
    auto it = map.find(impl_key);
    if (it != map.end()) return *it->second;
    if (map.size() >= kMaxExecutors) map.clear();
    auto& ptr = map[impl_key];
    ptr = std::make_unique<TwinHelperCache>();
    return *ptr;
}

inline wgpu::TextureSampleType sample_type_for_load(uint8_t fmt, bool depth_aspect) {
    if (depth_aspect && format_is_depth(fmt)) return wgpu::TextureSampleType::Depth;
    const WgslSampleType st = texture_sample_type(fmt, true);
    if (st == WgslSampleType::Uint) return wgpu::TextureSampleType::Uint;
    if (st == WgslSampleType::Sint) return wgpu::TextureSampleType::Sint;
    return wgpu::TextureSampleType::UnfilterableFloat;
}

inline wgpu::RenderPipeline make_helper_render_pipe(const wgpu::Device& device, const std::string& wgsl_code,
                                                    wgpu::TextureSampleType sample_type,
                                                    wgpu::TextureViewDimension view_dim, bool multisampled,
                                                    wgpu::TextureFormat target_fmt, bool depth_target) {
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = wgsl_code.c_str();
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    wgpu::ShaderModule mod = device.CreateShaderModule(&md);
    if (!mod) return nullptr;
    wgpu::BindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = wgpu::ShaderStage::Fragment;
    le.texture.sampleType = sample_type;
    le.texture.viewDimension = view_dim;
    le.texture.multisampled = multisampled;
    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = 1;
    bgld.entries = &le;
    wgpu::BindGroupLayout bgl = device.CreateBindGroupLayout(&bgld);
    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    wgpu::RenderPipelineDescriptor pd{};
    pd.layout = device.CreatePipelineLayout(&pld);
    pd.vertex.module = mod;
    pd.vertex.entryPoint = "vs";
    wgpu::FragmentState fs{};
    fs.module = mod;
    fs.entryPoint = "fs";
    wgpu::ColorTargetState ct{};
    wgpu::DepthStencilState ds{};
    if (depth_target) {
        ds.format = target_fmt;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Always;
        pd.depthStencil = &ds;
    } else {
        ct.format = target_fmt;
        fs.targetCount = 1;
        fs.targets = &ct;
    }
    pd.fragment = &fs;
    return device.CreateRenderPipeline(&pd);
}

inline wgpu::RenderPipeline depth_ms_copy_pipeline_for(const wgpu::Device& device, TwinHelperCache& cache,
                                                       DepthRead k, uint8_t src_format, wgpu::TextureFormat dst_fmt) {
    cache.sync_device(device);
    const uint32_t key = static_cast<uint32_t>(k) * 256u + src_format;
    auto it = cache.depth_ms_pipes.find(key);
    if (it != cache.depth_ms_pipes.end()) return it->second;
    const wgpu::TextureSampleType st =
        k == DepthRead::TwinStencilRG8 ? wgpu::TextureSampleType::Uint : wgpu::TextureSampleType::Depth;
    wgpu::RenderPipeline p = make_helper_render_pipe(device, depth_twin_ms_wgsl(k, src_format), st,
                                                     wgpu::TextureViewDimension::e2D, true, dst_fmt, false);
    cache.depth_ms_pipes[key] = p;
    return p;
}

inline wgpu::RenderPipeline float_depth_pipeline_for(const wgpu::Device& device, TwinHelperCache& cache,
                                                     uint8_t src_format, uint32_t sample_count) {
    cache.sync_device(device);
    const bool ms = sample_count > 1;
    const uint32_t key = uint32_t{src_format} | (ms ? 0x100u : 0u);
    auto it = cache.float_depth_pipes.find(key);
    if (it != cache.float_depth_pipes.end()) return it->second;
    const wgpu::TextureSampleType st = sample_type_for_load(src_format, true);
    wgpu::RenderPipeline p = make_helper_render_pipe(device, float_depth_twin_wgsl_for(src_format, sample_count), st,
                                                     wgpu::TextureViewDimension::e2D, ms,
                                                     wgpu::TextureFormat::Depth32Float, true);
    cache.float_depth_pipes[key] = p;
    return p;
}

inline wgpu::RenderPipeline norm16_conv_pipeline_for(const wgpu::Device& device, TwinHelperCache& cache,
                                                     uint8_t src_format, uint8_t view_norm_fmt, bool vol,
                                                     bool float32_filterable) {
    cache.sync_device(device);
    const uint32_t key = uint32_t{src_format} | (uint32_t{view_norm_fmt} << 8) | (vol ? 0x10000u : 0u) |
                         (float32_filterable ? 0x20000u : 0u);
    auto it = cache.norm16_conv_pipes.find(key);
    if (it != cache.norm16_conv_pipes.end()) return it->second;
    const uint8_t dst_code = norm16_twin_format_code(view_norm_fmt, float32_filterable);
    const wgpu::TextureSampleType st = sample_type_for_load(src_format, false);
    const wgpu::TextureViewDimension vd = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
    wgpu::RenderPipeline p = make_helper_render_pipe(device, norm16_convert_wgsl(src_format, view_norm_fmt, vol), st,
                                                     vd, false, wgpu_format(dst_code), false);
    cache.norm16_conv_pipes[key] = p;
    return p;
}

inline wgpu::RenderPipeline stencil_conv_pipeline_for(const wgpu::Device& device, TwinHelperCache& cache,
                                                      uint8_t target_fmt, bool ms) {
    cache.sync_device(device);
    const uint32_t key = uint32_t{target_fmt} | (ms ? 0x100u : 0u);
    auto it = cache.stencil_conv_pipes.find(key);
    if (it != cache.stencil_conv_pipes.end()) return it->second;
    wgpu::RenderPipeline p =
        make_helper_render_pipe(device, stencil_convert_wgsl(target_fmt, ms), wgpu::TextureSampleType::Uint,
                                wgpu::TextureViewDimension::e2D, ms, wgpu_format(target_fmt), target_fmt == 48u);
    cache.stencil_conv_pipes[key] = p;
    return p;
}

inline wgpu::RenderPipeline cube_blit_pipeline_for(const wgpu::Device& device, TwinHelperCache& cache,
                                                   uint8_t src_format, uint8_t dst_format, bool is_rgb9e5) {
    cache.sync_device(device);
    if (is_rgb9e5) {
        if (!cache.cube_rgb9e5_pipe) {
            static const char* const kCode =
                "struct VsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };\n"
                "@vertex fn vs(@builtin(vertex_index) vid: u32) -> VsOut {\n"
                "  let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);\n"
                "  var o: VsOut; o.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2f(x, y); return o;\n}\n"
                "@group(0) @binding(0) var src: texture_2d<u32>;\n"
                "@fragment fn fs(in: VsOut) -> @location(0) vec4f {\n"
                "  let dims = vec2f(textureDimensions(src, 0));\n"
                "  let coord = clamp(vec2i(in.uv * dims), vec2i(0), max(vec2i(dims) - vec2i(1), vec2i(0)));\n"
                "  let b = textureLoad(src, coord, 0).x;\n"
                "  let s = ldexp(1.0, i32((b >> 27u) & 31u) - 24);\n"
                "  return vec4f(f32(b & 511u) * s, f32((b >> 9u) & 511u) * s, f32((b >> 18u) & 511u) * s, 1.0);\n}\n";
            cache.cube_rgb9e5_pipe =
                make_helper_render_pipe(device, kCode, wgpu::TextureSampleType::Uint,
                                        wgpu::TextureViewDimension::e2D, false, wgpu::TextureFormat::RGBA16Float, false);
        }
        return cache.cube_rgb9e5_pipe;
    }
    const uint32_t key = uint32_t{src_format} | (uint32_t{dst_format} << 8);
    auto it = cache.cube_blit_pipes.find(key);
    if (it != cache.cube_blit_pipes.end()) return it->second;
    const wgpu::TextureSampleType st = sample_type_for_load(src_format, true);
    wgpu::RenderPipeline p = make_helper_render_pipe(device, cube_blit_wgsl(src_format, dst_format), st,
                                                     wgpu::TextureViewDimension::e2D, false, wgpu_format(dst_format),
                                                     dst_format == 48u);
    cache.cube_blit_pipes[key] = p;
    return p;
}

inline uint8_t pick_cube_twin_target(const TextureEntry& t, const GpuTextureViewDesc& ev, uint8_t layout_subtype,
                                     bool float32_filterable, bool tier1, uint8_t* mode_out) {
    if (mode_out) *mode_out = 0u;
    const bool square = (t.geom.width == t.geom.height);
    const uint8_t tex_fmt = ev.format ? ev.format : t.geom.format;
    if (layout_subtype == 2u) {
        return (square && format_is_depth(t.geom.format)) ? t.geom.format : 48u;
    }
    if (format_is_depth(t.geom.format)) {
        const DepthRead dr = pick_depth_read(layout_subtype, false, t.geom.format, ev.aspect, 1u, 1u, float32_filterable);
        if (dr == DepthRead::Direct) return square ? t.geom.format : 16u;
        if (dr == DepthRead::TwinF32) return 16u;
        if (dr == DepthRead::TwinF16) return 9u;
        if (dr == DepthRead::TwinU32) return 14u;
        if (dr == DepthRead::TwinS32) return 15u;
        if (dr == DepthRead::TwinStencilRG8) return 12u;
        if (layout_subtype <= 1u) return 10u;  // rg8unorm stencil
        if (layout_subtype == 3u) return 20u;  // rg16sint stencil
        return 0u;
    }
    if (layout_subtype <= 1u && t.geom.format == 14u && ev.format == 29u) {
        if (mode_out) *mode_out = 1u;
        return 40u;  // rgba16float
    }
    if (integer_sample_type_mismatch(layout_subtype, tex_fmt) ||
        cross_type_view_needs_bitcast_twin(t.geom.format, ev.format)) {
        const uint8_t bt = bitcast_twin_target_format(t.geom.format, layout_subtype, ev.format, float32_filterable, tier1);
        if (bt) return square ? bt : (layout_subtype == 4u ? 41u : layout_subtype == 3u ? 42u : 40u);
        if (const uint8_t n16 = norm16_cross_type_target_format(t.geom.format, layout_subtype, ev.format, tier1)) {
            if (mode_out) *mode_out = 2u;  // render-blit normalized conversion (never raw bitcast)
            return norm16_twin_format_code(n16, float32_filterable);
        }
        return 0u;
    }
    if (unfilterable_float_mismatch(layout_subtype, tex_fmt, float32_filterable)) {
        if (norm16_components(tex_fmt)) return norm16_twin_format_code(tex_fmt, float32_filterable);
        return 40u;
    }
    if (square) return t.geom.format;
    if (layout_subtype == 4u) return 41u;
    if (layout_subtype == 3u) return 42u;
    return 40u;
}

inline wgpu::TextureViewDescriptor cube_twin_view_desc(const TextureEntry& t, uint8_t target_fmt,
                                                       const GpuTextureViewDesc& ev, uint8_t entry_dim) {
    const uint32_t s = std::max(t.geom.width, t.geom.height);
    const uint32_t mips = std::min(std::max(1u, t.geom.mips), max_mip_levels(s, s, 1u, 1u));
    const uint32_t bm = std::min<uint32_t>(ev.base_mip_level, mips - 1u);
    const uint32_t mc = ev.mip_level_count ? std::min<uint32_t>(ev.mip_level_count, mips - bm) : (mips - bm);
    wgpu::TextureViewDescriptor vd{};
    const uint8_t vfmt = (ev.format && srgb_sibling(target_fmt) == ev.format) ? ev.format : target_fmt;
    vd.format = wgpu_format(vfmt);
    if (format_is_depth(target_fmt) && (target_fmt == 47u || target_fmt == 49u)) {
        vd.aspect = wgpu::TextureAspect::DepthOnly;
        vd.format = target_fmt == 49u ? wgpu::TextureFormat::Depth32Float : wgpu::TextureFormat::Depth24Plus;
    }
    vd.dimension = entry_dim == 5u ? wgpu::TextureViewDimension::CubeArray : wgpu::TextureViewDimension::Cube;
    vd.baseMipLevel = bm;
    vd.mipLevelCount = mc;
    vd.baseArrayLayer = 0u;
    vd.arrayLayerCount = 6u;
    return vd;
}

inline wgpu::Texture create_tagged_twin(const wgpu::Device& device, const DeviceFeatures& features,
                                        const TwinHelperCache& cache, uint32_t id, const TextureEntry& t,
                                        uint8_t tagged_fmt) {
    const uint8_t tag = tagged_fmt & kTwinTagMask;
    const uint8_t fmt = tagged_fmt & kTwinFormatMask;
    if (!format_valid(fmt)) return nullptr;
    if (tag == kNorm16ConvertTag) {
        if (t.sample_count != 1 || t.geom.dimension == 0) return nullptr;
        const uint8_t dst_code = norm16_twin_format_code(fmt, features.float32_filterable);
        if (!dst_code) return nullptr;
        wgpu::TextureDescriptor td{};
        td.dimension = t.geom.dimension == 2 ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
        td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
        td.format = wgpu_format(dst_code);
        td.mipLevelCount = t.geom.mips;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
        return device.CreateTexture(&td);
    }
    if (tag == kStencilConvertTag) {
        if (t.geom.dimension != 1) return nullptr;
        wgpu::TextureDescriptor td{};
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
        td.format = wgpu_format(fmt);
        td.mipLevelCount = t.geom.mips;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
        return device.CreateTexture(&td);
    }
    if (tag == kCubeTwinTag) {
        if (t.sample_count != 1 || t.geom.dimension != 1) return nullptr;
        const uint32_t s = std::max(t.geom.width, t.geom.height);
        const uint32_t mips = std::min(std::max(1u, t.geom.mips), max_mip_levels(s, s, 1u, 1u));
        const bool square = (t.geom.width == t.geom.height);
        const uint8_t cmode = cache.cube_mode(id, tagged_fmt);
        const bool direct_copy = square && fmt == t.geom.format && cmode == 0u;
        const bool bitcast_copy = !direct_copy && square && cmode == 0u && !format_is_depth_or_stencil(t.geom.format) &&
                                  !format_is_depth_or_stencil(fmt) && !format_is_bc(t.geom.format) &&
                                  !format_is_bc(fmt) && format_info(t.geom.format).bytes == format_info(fmt).bytes;
        wgpu::TextureDescriptor td{};
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {s, s, 6u};
        td.format = wgpu_format(fmt);
        td.mipLevelCount = mips;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;
        if (!direct_copy && !bitcast_copy) td.usage |= wgpu::TextureUsage::RenderAttachment;
        wgpu::TextureFormat sib_fmt = wgpu::TextureFormat::Undefined;
        if (const uint8_t sib = srgb_sibling(fmt)) {
            sib_fmt = wgpu_format(sib);
            td.viewFormatCount = 1;
            td.viewFormats = &sib_fmt;
        }
        return device.CreateTexture(&td);
    }
    return nullptr;
}

inline void refresh_tagged_twin(const wgpu::Device& device, const DeviceFeatures& features, TwinHelperCache& cache,
                                wgpu::CommandEncoder& enc, uint32_t id, const TextureEntry& t, uint8_t tagged_fmt,
                                const wgpu::Texture& dst_tex, wgpu::Buffer& scratch_buf, uint64_t& scratch_bytes) {
    const uint8_t tag = tagged_fmt & kTwinTagMask;
    const uint8_t fmt = tagged_fmt & kTwinFormatMask;
    if (tag == kNorm16ConvertTag) {
        const bool vol = t.geom.dimension == 2;
        wgpu::RenderPipeline pipe =
            norm16_conv_pipeline_for(device, cache, t.geom.format, fmt, vol, features.float32_filterable);
        if (!pipe) return;
        const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
        const wgpu::TextureFormat dst_wfmt = wgpu_format(norm16_twin_format_code(fmt, features.float32_filterable));
        for (uint32_t m = 0; m < t.geom.mips; ++m) {
            const uint32_t slices = vol ? std::max(1u, t.geom.depth_or_layers >> m) : t.geom.depth_or_layers;
            for (uint32_t l = 0; l < slices; ++l) {
                wgpu::TextureViewDescriptor sv{};
                sv.dimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
                sv.baseMipLevel = m; sv.mipLevelCount = 1;
                if (!vol) { sv.baseArrayLayer = l; sv.arrayLayerCount = 1; }
                wgpu::TextureViewDescriptor dv = sv;
                dv.format = dst_wfmt;
                wgpu::BindGroupEntry be{};
                be.binding = 0;
                be.textureView = t.texture.CreateView(&sv);
                wgpu::BindGroupDescriptor bd{};
                bd.layout = bgl; bd.entryCount = 1; bd.entries = &be;
                wgpu::RenderPassColorAttachment ca{};
                ca.view = dst_tex.CreateView(&dv);
                ca.loadOp = wgpu::LoadOp::Clear;
                ca.storeOp = wgpu::StoreOp::Store;
                if (vol) ca.depthSlice = l;
                wgpu::RenderPassDescriptor rp{};
                rp.colorAttachmentCount = 1; rp.colorAttachments = &ca;
                wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                pass.SetPipeline(pipe);
                pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                pass.Draw(3, 1, 0, vol ? l : 0);
                pass.End();
            }
        }
        return;
    }
    if (tag == kStencilConvertTag) {
        const bool ms = t.sample_count > 1;
        wgpu::RenderPipeline pipe = stencil_conv_pipeline_for(device, cache, fmt, ms);
        if (!pipe) return;
        const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
        const bool is_depth_dst = (fmt == 48u);
        for (uint32_t m = 0; m < t.geom.mips; ++m) {
            for (uint32_t l = 0; l < t.geom.depth_or_layers; ++l) {
                wgpu::TextureViewDescriptor sv{};
                sv.dimension = wgpu::TextureViewDimension::e2D;
                sv.aspect = t.geom.format == 44u ? wgpu::TextureAspect::All : wgpu::TextureAspect::StencilOnly;
                sv.baseMipLevel = m; sv.mipLevelCount = 1;
                sv.baseArrayLayer = l; sv.arrayLayerCount = 1;
                wgpu::TextureViewDescriptor dv{};
                dv.dimension = wgpu::TextureViewDimension::e2D;
                dv.format = wgpu_format(fmt);
                dv.baseMipLevel = m; dv.mipLevelCount = 1;
                dv.baseArrayLayer = l; dv.arrayLayerCount = 1;
                wgpu::BindGroupEntry be{};
                be.binding = 0;
                be.textureView = t.texture.CreateView(&sv);
                wgpu::BindGroupDescriptor bd{};
                bd.layout = bgl; bd.entryCount = 1; bd.entries = &be;
                wgpu::RenderPassDescriptor rp{};
                wgpu::RenderPassColorAttachment ca{};
                wgpu::RenderPassDepthStencilAttachment da{};
                if (is_depth_dst) {
                    da.view = dst_tex.CreateView(&dv);
                    da.depthLoadOp = wgpu::LoadOp::Clear;
                    da.depthStoreOp = wgpu::StoreOp::Store;
                    da.depthClearValue = 1.0f;
                    rp.depthStencilAttachment = &da;
                } else {
                    ca.view = dst_tex.CreateView(&dv);
                    ca.loadOp = wgpu::LoadOp::Clear;
                    ca.storeOp = wgpu::StoreOp::Store;
                    rp.colorAttachmentCount = 1; rp.colorAttachments = &ca;
                }
                wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                pass.SetPipeline(pipe);
                pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                pass.Draw(3);
                pass.End();
            }
        }
        return;
    }
    if (tag == kCubeTwinTag) {
        const uint32_t s = std::max(t.geom.width, t.geom.height);
        const uint32_t mips = std::min(std::max(1u, t.geom.mips), max_mip_levels(s, s, 1u, 1u));
        const uint32_t layers = std::max(1u, t.geom.depth_or_layers);
        const uint32_t base_layer = cache.cube_base_layer(id, tagged_fmt);
        const bool square = (t.geom.width == t.geom.height);
        const uint8_t cmode = cache.cube_mode(id, tagged_fmt);
        const bool is_rgb9e5 = (cmode == 1u);
        const bool direct_copy = square && fmt == t.geom.format && cmode == 0u;
        const bool bitcast_copy = !direct_copy && square && cmode == 0u && !format_is_depth_or_stencil(t.geom.format) &&
                                  !format_is_depth_or_stencil(fmt) && !format_is_bc(t.geom.format) &&
                                  !format_is_bc(fmt) && format_info(t.geom.format).bytes == format_info(fmt).bytes;
        if (direct_copy) {
            const FormatInfo& fi = format_info(t.geom.format);
            const uint32_t bw = fi.compressed ? fi.block_w : 1u, bh = fi.compressed ? fi.block_h : 1u;
            for (uint32_t m = 0; m < mips; ++m) {
                const uint32_t mw = ((std::max(1u, t.geom.width >> m) + bw - 1u) / bw) * bw;
                const uint32_t mh = ((std::max(1u, t.geom.height >> m) + bh - 1u) / bh) * bh;
                const wgpu::Extent3D ext{mw, mh, 1u};
                for (uint32_t f = 0; f < 6u; ++f) {
                    const uint32_t sl = std::min(base_layer + f, layers - 1u);
                    wgpu::TexelCopyTextureInfo src{};
                    src.texture = t.texture; src.mipLevel = m; src.origin = {0, 0, sl}; src.aspect = wgpu::TextureAspect::All;
                    wgpu::TexelCopyTextureInfo dst{};
                    dst.texture = dst_tex; dst.mipLevel = m; dst.origin = {0, 0, f}; dst.aspect = wgpu::TextureAspect::All;
                    enc.CopyTextureToTexture(&src, &dst, &ext);
                }
            }
            return;
        }
        if (bitcast_copy) {
            const uint32_t bpp = format_info(t.geom.format).bytes;
            const uint32_t row0 = (t.geom.width * bpp + 255u) & ~255u;
            const uint64_t need = uint64_t{row0} * t.geom.height;
            if (need == 0) return;
            if (!scratch_buf || scratch_bytes < need) {
                wgpu::BufferDescriptor bd{};
                bd.size = need;
                bd.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
                scratch_buf = device.CreateBuffer(&bd);
                scratch_bytes = scratch_buf ? need : 0;
                if (!scratch_buf) return;
            }
            for (uint32_t m = 0; m < mips; ++m) {
                const uint32_t mw = std::max(1u, t.geom.width >> m), mh = std::max(1u, t.geom.height >> m);
                const uint32_t bpr = (mw * bpp + 255u) & ~255u;
                wgpu::TexelCopyBufferInfo bi{};
                bi.buffer = scratch_buf; bi.layout.bytesPerRow = bpr; bi.layout.rowsPerImage = mh;
                const wgpu::Extent3D ext{mw, mh, 1u};
                for (uint32_t f = 0; f < 6u; ++f) {
                    const uint32_t sl = std::min(base_layer + f, layers - 1u);
                    wgpu::TexelCopyTextureInfo src{};
                    src.texture = t.texture; src.mipLevel = m; src.origin = {0, 0, sl};
                    wgpu::TexelCopyTextureInfo dst{};
                    dst.texture = dst_tex; dst.mipLevel = m; dst.origin = {0, 0, f};
                    enc.CopyTextureToBuffer(&src, &bi, &ext);
                    enc.CopyBufferToTexture(&bi, &dst, &ext);
                }
            }
            return;
        }
        const bool stencil_src = (t.geom.format == 47u || t.geom.format == 49u) &&
                                 (fmt == 12u || fmt == 10u || fmt == 20u);
        const uint8_t eff_src_fmt = stencil_src ? 44u : t.geom.format;
        wgpu::RenderPipeline pipe = cube_blit_pipeline_for(device, cache, eff_src_fmt, fmt, is_rgb9e5);
        if (!pipe) return;
        const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
        const bool is_depth_dst = (fmt == 48u);
        for (uint32_t m = 0; m < mips; ++m) {
            const uint32_t sm = std::min(m, std::max(1u, t.geom.mips) - 1u);
            for (uint32_t f = 0; f < 6u; ++f) {
                const uint32_t sl = std::min(base_layer + f, layers - 1u);
                wgpu::TextureViewDescriptor sv{};
                sv.dimension = wgpu::TextureViewDimension::e2D;
                sv.baseMipLevel = sm; sv.mipLevelCount = 1;
                sv.baseArrayLayer = sl; sv.arrayLayerCount = 1;
                if (stencil_src) sv.aspect = wgpu::TextureAspect::StencilOnly;
                else if (format_is_depth(t.geom.format)) sv.aspect = wgpu::TextureAspect::DepthOnly;
                wgpu::TextureViewDescriptor dv{};
                dv.dimension = wgpu::TextureViewDimension::e2D;
                dv.format = wgpu_format(fmt);
                dv.baseMipLevel = m; dv.mipLevelCount = 1;
                dv.baseArrayLayer = f; dv.arrayLayerCount = 1;
                wgpu::BindGroupEntry be{};
                be.binding = 0;
                be.textureView = t.texture.CreateView(&sv);
                wgpu::BindGroupDescriptor bd{};
                bd.layout = bgl; bd.entryCount = 1; bd.entries = &be;
                wgpu::RenderPassDescriptor rp{};
                wgpu::RenderPassColorAttachment ca{};
                wgpu::RenderPassDepthStencilAttachment da{};
                if (is_depth_dst) {
                    da.view = dst_tex.CreateView(&dv);
                    da.depthLoadOp = wgpu::LoadOp::Clear;
                    da.depthStoreOp = wgpu::StoreOp::Store;
                    da.depthClearValue = 1.0f;
                    rp.depthStencilAttachment = &da;
                } else {
                    ca.view = dst_tex.CreateView(&dv);
                    ca.loadOp = wgpu::LoadOp::Clear;
                    ca.storeOp = wgpu::StoreOp::Store;
                    rp.colorAttachmentCount = 1; rp.colorAttachments = &ca;
                }
                wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                pass.SetPipeline(pipe);
                pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                pass.Draw(3);
                pass.End();
            }
        }
    }
}

template <class TimerFn>
inline void refresh_float_depth_twin_any(const wgpu::Device& device, TwinHelperCache& cache,
                                         wgpu::CommandEncoder& enc, TextureEntry& t, TimerFn&& apply_timer) {
    wgpu::RenderPipeline pipe = float_depth_pipeline_for(device, cache, t.geom.format, t.sample_count);
    if (!pipe) return;
    const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
    for (uint32_t m = 0; m < t.geom.mips; ++m) {
        for (uint32_t l = 0; l < t.geom.depth_or_layers; ++l) {
            wgpu::TextureViewDescriptor sv{};
            sv.dimension = wgpu::TextureViewDimension::e2D;
            sv.baseMipLevel = m; sv.mipLevelCount = 1;
            sv.baseArrayLayer = l; sv.arrayLayerCount = 1;
            if (format_is_depth(t.geom.format)) sv.aspect = wgpu::TextureAspect::DepthOnly;
            wgpu::TextureViewDescriptor dv{};
            dv.dimension = wgpu::TextureViewDimension::e2D;
            dv.format = wgpu::TextureFormat::Depth32Float;
            dv.baseMipLevel = m; dv.mipLevelCount = 1;
            dv.baseArrayLayer = l; dv.arrayLayerCount = 1;
            wgpu::BindGroupEntry be{};
            be.binding = 0;
            be.textureView = t.texture.CreateView(&sv);
            wgpu::BindGroupDescriptor bd{};
            bd.layout = bgl; bd.entryCount = 1; bd.entries = &be;
            wgpu::RenderPassDepthStencilAttachment da{};
            da.view = t.float_depth_twin.tex.CreateView(&dv);
            da.depthLoadOp = wgpu::LoadOp::Clear;
            da.depthStoreOp = wgpu::StoreOp::Store;
            da.depthClearValue = 1.0f;
            wgpu::RenderPassDescriptor rp{};
            rp.depthStencilAttachment = &da;
            wgpu::PassTimestampWrites tw{};
            if (apply_timer(&tw)) rp.timestampWrites = &tw;
            wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
            pass.SetPipeline(pipe);
            pass.SetBindGroup(0, device.CreateBindGroup(&bd));
            pass.Draw(3);
            pass.End();
        }
    }
}

inline void log_depth_layout_dummy_if_enabled(uint64_t count, const char* site, uint32_t res_id,
                                              const TextureEntry& t, const GpuTextureViewDesc& orig_view,
                                              uint8_t eff_aspect, uint8_t lsub, bool lms, uint32_t binding) {
    if (count > 60 || !std::getenv("PG6_LOG_DEPTH_LAYOUT_DUMMIES")) return;
    std::fprintf(stderr, "depth_layout_dummy(%s) tex=%u texfmt=%u viewfmt=%u asp=%u lsub=%u ms=%d samp=%u dim=%u %ux%ux%u b=%u\n",
                 site, res_id, static_cast<unsigned>(t.geom.format), static_cast<unsigned>(orig_view.format),
                 static_cast<unsigned>(eff_aspect), static_cast<unsigned>(lsub), static_cast<int>(lms), t.sample_count,
                 static_cast<unsigned>(t.geom.dimension), t.geom.width, t.geom.height, t.geom.depth_or_layers, binding);
}

}  // namespace playgta6::gpu::native_exec
