#include "gpu/msaa_resolve_helpers.h"

#include <algorithm>

#include "abi/playgta6_abi.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu::d3d12_guest {

namespace {

constexpr std::string_view kMsaaResolveVs = R"(@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
)";

constexpr std::string_view kMsaaResolveFloatFs = R"(@group(0) @binding(0) var src: texture_multisampled_2d<f32>;
@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let c = vec2<i32>(pos.xy);
  return (textureLoad(src, c, 0) + textureLoad(src, c, 1) + textureLoad(src, c, 2) + textureLoad(src, c, 3)) * 0.25;
}
)";

constexpr std::string_view kMsaaResolveUintFs = R"(@group(0) @binding(0) var src: texture_multisampled_2d<u32>;
@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<u32> {
  return textureLoad(src, vec2<i32>(pos.xy), 0);
}
)";

constexpr std::string_view kMsaaResolveSintFs = R"(@group(0) @binding(0) var src: texture_multisampled_2d<i32>;
@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<i32> {
  return textureLoad(src, vec2<i32>(pos.xy), 0);
}
)";

constexpr std::string_view kMsaaResolveDepthFs = R"(@group(0) @binding(0) var src: texture_depth_multisampled_2d;
@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
  return textureLoad(src, vec2<i32>(pos.xy), 0);
}
)";

GpuTextureSampleType sample_type_for_kind(MsaaResolveKind kind) noexcept {
    switch (kind) {
    case MsaaResolveKind::Depth:
        return GpuTextureSampleType::Depth;
    case MsaaResolveKind::Uint:
        return GpuTextureSampleType::Uint;
    case MsaaResolveKind::Sint:
        return GpuTextureSampleType::Sint;
    case MsaaResolveKind::Float:
    default:
        return GpuTextureSampleType::UnfilterableFloat;
    }
}

MsaaResolveCache::StageSet& stage_set_for_kind(MsaaResolveCache& cache, MsaaResolveKind kind) noexcept {
    switch (kind) {
    case MsaaResolveKind::Depth:
        return cache.depth;
    case MsaaResolveKind::Uint:
        return cache.color_uint;
    case MsaaResolveKind::Sint:
        return cache.color_sint;
    case MsaaResolveKind::Float:
    default:
        return cache.color_float;
    }
}

bool formats_copy_compatible(pso::WgpuTextureFormat a, pso::WgpuTextureFormat b) noexcept {
    if (a == b) {
        return true;
    }
    const pso::WgpuTextureFormat sib = pso::srgb_sibling(a);
    return sib != pso::WgpuTextureFormat::Undefined && sib == b;
}

}  // namespace

MsaaResolveKind classify_msaa_resolve_format(pso::WgpuTextureFormat format) noexcept {
    using F = pso::WgpuTextureFormat;
    if (pso::has_depth_aspect(format)) {
        return MsaaResolveKind::Depth;
    }
    switch (format) {
    case F::R8Unorm:
    case F::R8Snorm:
    case F::R16Unorm:
    case F::R16Snorm:
    case F::R16Float:
    case F::Rg8Unorm:
    case F::Rg8Snorm:
    case F::R32Float:
    case F::Rg16Unorm:
    case F::Rg16Snorm:
    case F::Rg16Float:
    case F::Rgba8Unorm:
    case F::Rgba8UnormSrgb:
    case F::Rgba8Snorm:
    case F::Bgra8Unorm:
    case F::Bgra8UnormSrgb:
    case F::Rgb10a2Unorm:
    case F::Rg11b10Ufloat:
    case F::Rg32Float:
    case F::Rgba16Unorm:
    case F::Rgba16Snorm:
    case F::Rgba16Float:
    case F::Rgba32Float:
        return MsaaResolveKind::Float;
    case F::R8Uint:
    case F::R16Uint:
    case F::Rg8Uint:
    case F::R32Uint:
    case F::Rg16Uint:
    case F::Rgba8Uint:
    case F::Rgb10a2Uint:
    case F::Rg32Uint:
    case F::Rgba16Uint:
    case F::Rgba32Uint:
        return MsaaResolveKind::Uint;
    case F::R8Sint:
    case F::R16Sint:
    case F::Rg8Sint:
    case F::R32Sint:
    case F::Rg16Sint:
    case F::Rgba8Sint:
    case F::Rg32Sint:
    case F::Rgba16Sint:
    case F::Rgba32Sint:
        return MsaaResolveKind::Sint;
    default:
        return MsaaResolveKind::Unsupported;
    }
}

std::string_view msaa_resolve_fs_wgsl(MsaaResolveKind kind) noexcept {
    switch (kind) {
    case MsaaResolveKind::Float:
        return kMsaaResolveFloatFs;
    case MsaaResolveKind::Uint:
        return kMsaaResolveUintFs;
    case MsaaResolveKind::Sint:
        return kMsaaResolveSintFs;
    case MsaaResolveKind::Depth:
        return kMsaaResolveDepthFs;
    default:
        return {};
    }
}

bool emit_msaa_resolve_impl(MsaaResolveCache& cache,
                            std::mutex& cache_mutex,
                            bridge::StateBridgeDevice& bridge,
                            const MsaaResolveCallbacks& cb,
                            uint32_t dst_texture_id,
                            uint32_t dst_mip,
                            uint32_t dst_layer,
                            uint32_t src_texture_id,
                            uint32_t src_layer,
                            uint32_t resolve_dxgi_format,
                            bool dst_attachable,
                            CommandEncoder& enc) {
    bridge::TextureInfo dst_info{}, src_info{};
    if (dst_texture_id == 0u || src_texture_id == 0u || !bridge.texture_info(dst_texture_id, &dst_info) ||
        !bridge.texture_info(src_texture_id, &src_info)) {
        return false;
    }
    if (dst_info.dimension != GpuTextureDimension::Dim2D || src_info.dimension != GpuTextureDimension::Dim2D ||
        src_info.sample_count <= 1u || dst_info.sample_count != 1u || dst_mip >= dst_info.mip_levels ||
        dst_layer >= std::max<uint32_t>(1u, dst_info.depth_or_array_size) ||
        src_layer >= std::max<uint32_t>(1u, src_info.depth_or_array_size)) {
        return false;
    }
    const uint32_t dst_mip_w = std::max<uint32_t>(1u, dst_info.width >> dst_mip);
    const uint32_t dst_mip_h = std::max<uint32_t>(1u, dst_info.height >> dst_mip);
    if (src_info.width != dst_mip_w || src_info.height != dst_mip_h) {
        return false;
    }
    uint32_t host_dst_mip = dst_mip;
    if (!bridge.translate_host_mip(dst_texture_id, &host_dst_mip)) {
        return true;  // mip trimmed by texture_budget: cleanly skipped
    }

    const uint32_t features = bridge.options().features;
    const auto resolve_dxgi = static_cast<pso::DxgiFormat>(resolve_dxgi_format);
    const pso::TextureFormatMapping depth_map =
        pso::map_texture_format(resolve_dxgi, pso::FormatUsage::DepthStencil, features);
    const bool is_depth = depth_map.supported() && pso::has_depth_aspect(depth_map.format);

    pso::WgpuTextureFormat dst_wgpu = pso::WgpuTextureFormat::Undefined;
    pso::WgpuTextureFormat src_wgpu = pso::WgpuTextureFormat::Undefined;
    MsaaResolveKind kind = MsaaResolveKind::Unsupported;

    if (is_depth) {
        dst_wgpu = depth_map.format;
        if (dst_info.created_format != pso::WgpuTextureFormat::Undefined &&
            pso::has_depth_aspect(dst_info.created_format)) {
            dst_wgpu = dst_info.created_format;
        }
        src_wgpu = dst_wgpu;
        kind = MsaaResolveKind::Depth;
    } else {
        const pso::TextureFormatMapping rt_map =
            pso::map_texture_format(resolve_dxgi, pso::FormatUsage::RenderTarget, features);
        if (!rt_map.supported() || !pso::is_color_renderable(rt_map.format, features)) {
            return false;
        }
        kind = classify_msaa_resolve_format(rt_map.format);
        if (kind == MsaaResolveKind::Unsupported) {
            return false;
        }
        dst_wgpu = rt_map.format;
        src_wgpu = rt_map.format;
    }

    const bool use_scratch_copy = !dst_attachable && !dst_info.swapchain;
    if (use_scratch_copy && dst_info.created_format != pso::WgpuTextureFormat::Undefined &&
        !formats_copy_compatible(dst_wgpu, dst_info.created_format)) {
        return false;
    }

    const uint8_t dst_fmt_code = static_cast<uint8_t>(dst_wgpu);
    uint32_t group_layout_id = 0;
    uint32_t pipeline_id = 0;
    uint32_t scratch_texture_id = 0;
    uint32_t evicted_scratch_id = 0;
    CommandEncoder setup;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (cache.vs == 0u) {
            cache.vs = cb.allocate_id();
            setup.create_shader_module(cache.vs, GpuShaderStage::Vertex, kMsaaResolveVs);
        }
        MsaaResolveCache::StageSet& st = stage_set_for_kind(cache, kind);
        if (st.fs == 0u) {
            st.fs = cb.allocate_id();
            setup.create_shader_module(st.fs, GpuShaderStage::Fragment, msaa_resolve_fs_wgsl(kind));
            GpuBindGroupLayoutEntry entry{};
            entry.binding = 0;
            entry.visibility = GpuShaderStageBits::Fragment;
            entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
            entry.binding_type = static_cast<uint8_t>(sample_type_for_kind(kind));
            entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
            entry.flags = GpuBindGroupLayoutEntryFlags::Multisampled;
            st.group_layout = cb.allocate_id();
            GpuCreateBindGroupLayoutPayload bgl{};
            bgl.id = st.group_layout;
            bgl.entry_count = 1;
            setup.emit_packet(GpuOpcode::CreateBindGroupLayout, &bgl, sizeof(bgl), &entry, sizeof(entry));
            st.pipeline_layout = cb.allocate_id();
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = st.pipeline_layout;
            pl.bind_group_layout_count = 1;
            setup.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &st.group_layout, sizeof(uint32_t));
        }
        group_layout_id = st.group_layout;
        uint32_t& pipe = st.pipelines[dst_fmt_code];
        if (pipe == 0u) {
            pipe = cb.allocate_id();
            GpuCreateRenderPipeline2Payload rp{};
            rp.id = pipe;
            rp.vs_module_id = cache.vs;
            rp.fs_module_id = st.fs;
            rp.pipeline_layout_id = st.pipeline_layout;
            rp.key.vs_shader = 1;
            rp.key.ps_shader = 1;
            if (is_depth) {
                rp.key.color_target_count = 0;
                rp.key.depth_stencil.format = dst_fmt_code;
                rp.key.depth_stencil.depth_write_enabled = 1;
                rp.key.depth_stencil.depth_compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
                // WebGPU validation rejects CompareFunction::Undefined (0) on stencil faces when the
                // depth-stencil attachment format has a stencil aspect (e.g. depth24plus-stencil8).
                rp.key.depth_stencil.stencil_front.compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
                rp.key.depth_stencil.stencil_back.compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
            } else {
                rp.key.color_target_count = 1;
                rp.key.color_targets[0].format = dst_fmt_code;
                rp.key.color_targets[0].write_mask = 0xFu;
            }
            rp.key.primitive.topology = static_cast<uint8_t>(GpuPrimitiveTopology::TriangleList);
            rp.key.multisample.count = 1;
            rp.key.multisample.mask = 0xFFFFFFFFu;
            setup.emit_packet(GpuOpcode::CreateRenderPipeline2, &rp, sizeof(rp));
        }
        pipeline_id = pipe;

        if (use_scratch_copy) {
            const uint64_t tick = ++cache.scratch_tick;
            for (MsaaResolveCache::ScratchEntry& e : cache.scratch_textures) {
                if (e.format == dst_fmt_code && e.width == dst_mip_w && e.height == dst_mip_h) {
                    e.last_use = tick;
                    scratch_texture_id = e.texture_id;
                    break;
                }
            }
            if (scratch_texture_id == 0u) {
                if (cache.scratch_textures.size() >= MsaaResolveCache::kMaxScratchTextures) {
                    auto victim = std::min_element(
                        cache.scratch_textures.begin(), cache.scratch_textures.end(),
                        [](const MsaaResolveCache::ScratchEntry& a, const MsaaResolveCache::ScratchEntry& b) {
                            return a.last_use < b.last_use;
                        });
                    evicted_scratch_id = victim->texture_id;
                    cache.scratch_textures.erase(victim);
                }
                scratch_texture_id = cb.allocate_id();
                GpuCreateTexture2Payload ct{};
                ct.id = scratch_texture_id;
                ct.width = dst_mip_w;
                ct.height = dst_mip_h;
                ct.depth_or_layers = 1;
                ct.mip_levels = 1;
                ct.sample_count = 1;
                ct.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
                ct.format = dst_fmt_code;
                ct.usage_flags = GpuTextureUsage::RenderAttachment | GpuTextureUsage::CopySrc;
                setup.emit_packet(GpuOpcode::CreateTexture2, &ct, sizeof(ct));
                cache.scratch_textures.push_back(MsaaResolveCache::ScratchEntry{
                    dst_fmt_code, dst_mip_w, dst_mip_h, scratch_texture_id, tick});
            }
        }
    }
    if (!setup.empty()) {
        cb.submit_setup(setup);
    }
    if (evicted_scratch_id != 0u) {
        bridge.defer_destroy_resource(evicted_scratch_id);
    }

    // Create a transient bind group over the resolved source subresource.
    const uint32_t group_id = cb.allocate_id();
    GpuBindGroupEntry2 entry{};
    entry.binding = 0;
    entry.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
    entry.resource_id = src_texture_id;
    entry.view.format = is_depth ? 0u : static_cast<uint8_t>(src_wgpu);
    entry.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    entry.view.aspect = static_cast<uint8_t>(is_depth ? GpuTextureAspect::DepthOnly : GpuTextureAspect::All);
    entry.view.base_mip_level = 0;
    entry.view.mip_level_count = 1;
    entry.view.base_array_layer = src_layer;
    entry.view.array_layer_count = 1;
    GpuCreateBindGroup2Payload bg{};
    bg.id = group_id;
    bg.layout_id = group_layout_id;
    bg.entry_count = 1;
    enc.emit_packet(GpuOpcode::CreateBindGroup2, &bg, sizeof(bg), &entry, sizeof(entry));

    const uint32_t target_texture_id = use_scratch_copy ? scratch_texture_id : dst_texture_id;
    const uint16_t target_mip = use_scratch_copy ? 0u : static_cast<uint16_t>(host_dst_mip);
    const uint32_t target_layer = use_scratch_copy ? 0u : dst_layer;

    GpuBeginRenderPassPayload pass{};
    if (is_depth) {
        pass.color_count = 0;
        GpuRenderPassDepthStencilAttachment& d = pass.depth_stencil;
        d.texture_id = target_texture_id;
        d.depth_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        d.depth_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        d.depth_clear_value = 0.0f;
        if (pso::has_stencil_aspect(dst_wgpu)) {
            d.stencil_read_only = 1;
        }
        d.view.format = dst_fmt_code;
        d.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        d.view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
        d.view.base_mip_level = target_mip;
        d.view.mip_level_count = 1;
        d.view.base_array_layer = target_layer;
        d.view.array_layer_count = 1;
    } else {
        pass.color_count = 1;
        GpuRenderPassColorAttachment& c = pass.color[0];
        c.texture_id = (!use_scratch_copy && dst_info.swapchain) ? kGpuSwapchainTextureId : target_texture_id;
        c.load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        c.store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        c.view.format = dst_fmt_code;
        c.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        c.view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
        c.view.base_mip_level = target_mip;
        c.view.mip_level_count = 1;
        c.view.base_array_layer = target_layer;
        c.view.array_layer_count = 1;
    }
    enc.emit_packet(GpuOpcode::BeginRenderPass, &pass, sizeof(pass));
    enc.set_pipeline(pipeline_id);
    const GpuSetBindGroup2Payload set{0u, group_id, 0u, 0u};
    enc.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
    enc.draw(3, 1, 0, 0);
    enc.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);

    if (use_scratch_copy) {
        GpuCopyTexturePayload copy{};
        copy.dst_id = dst_texture_id;
        copy.src_id = scratch_texture_id;
        copy.dst_mip = host_dst_mip;
        copy.src_mip = 0;
        copy.dst_x = 0;
        copy.dst_y = 0;
        copy.dst_z = dst_layer;
        copy.src_x = 0;
        copy.src_y = 0;
        copy.src_z = 0;
        copy.width = dst_mip_w;
        copy.height = dst_mip_h;
        copy.depth_or_layers = 1;
        enc.emit_packet(kGpuOpcodeCopyTexture, &copy, sizeof(copy));
        bridge.note_encoder_resource_used(enc, scratch_texture_id);
    }

    bridge.note_encoder_resource_used(enc, src_texture_id);
    bridge.note_encoder_resource_used(enc, dst_texture_id);
    bridge.note_encoder_resource_used(enc, group_id);
    bridge.defer_destroy_resource(group_id);
    bridge.bind_group_budget().record_copy_destroyed();
    return true;
}

}  // namespace playgta6::gpu::d3d12_guest
