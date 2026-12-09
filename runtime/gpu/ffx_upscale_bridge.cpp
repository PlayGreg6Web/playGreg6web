#include "gpu/ffx_upscale_bridge.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"
#include "guest/com_bridge.h"
#include "os/os_shim.h"

namespace playgta6::gpu::ffx_upscale {

namespace {

constexpr uint32_t kUniformRingSlots = 16u;
constexpr uint32_t kUniformRingStride = 256u;  // WebGPU minUniformBufferOffsetAlignment
constexpr uint32_t kUniformRingBytes = kUniformRingSlots * kUniformRingStride;
constexpr size_t kMaxCachedBindGroups = 32u;
constexpr size_t kMaxScratchTextures = 4u;

constexpr uint32_t kFlagClampR9E5 = 1u << 0;
constexpr uint32_t kFlagEnableSharpening = 1u << 1;

struct alignas(16) UpscaleUniforms {
    float render_w = 1.0f;
    float render_h = 1.0f;
    float output_w = 1.0f;
    float output_h = 1.0f;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    float sharpness = 0.0f;
    uint32_t flags = 0u;
};
static_assert(sizeof(UpscaleUniforms) == 32);

constexpr std::string_view kUpscaleVs = R"(@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
)";

// Jitter-compensated 4x4 circular Lanczos2 (EASU-style polynomial kernel) with 2x2 neighborhood
// anti-ringing clamping and optional HDR-safe contrast-adaptive sharpening. Uses textureLoad with
// UnfilterableFloat so it is 100% standard WebGPU across all GPUs (no optional features required).
constexpr std::string_view kUpscaleFs = R"(struct UpscaleParams {
  render_size: vec2<f32>,
  output_size: vec2<f32>,
  jitter_offset: vec2<f32>,
  sharpness: f32,
  flags: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: UpscaleParams;

fn sanitize(c: vec4<f32>) -> vec4<f32> {
  let c1 = select(vec4<f32>(0.0), c, c >= vec4<f32>(-65504.0));
  return select(vec4<f32>(0.0), c1, c1 <= vec4<f32>(65504.0));
}

fn load_clamped(coord: vec2<i32>, max_c: vec2<i32>) -> vec4<f32> {
  return sanitize(textureLoad(src_tex, clamp(coord, vec2<i32>(0), max_c), 0));
}

fn lanczos2_weight(d2: f32) -> f32 {
  if (d2 >= 4.0) {
    return 0.0;
  }
  let a = 0.4 * d2 - 1.0;
  let b = 0.25 * d2 - 1.0;
  return (1.5625 * a * a - 0.5625) * (b * b);
}

@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let max_c = vec2<i32>(max(u.render_size - vec2<f32>(1.0), vec2<f32>(0.0)));
  let uv = pos.xy / max(u.output_size, vec2<f32>(1.0));
  let src_p = uv * u.render_size - vec2<f32>(0.5) + u.jitter_offset;
  let base = vec2<i32>(floor(src_p));
  let f = src_p - vec2<f32>(base);

  let c00 = load_clamped(base + vec2<i32>(0, 0), max_c);
  let c10 = load_clamped(base + vec2<i32>(1, 0), max_c);
  let c01 = load_clamped(base + vec2<i32>(0, 1), max_c);
  let c11 = load_clamped(base + vec2<i32>(1, 1), max_c);
  let min_c = min(min(c00, c10), min(c01, c11));
  let max_c_val = max(max(c00, c10), max(c01, c11));

  var accum = vec4<f32>(0.0);
  var wsum = 0.0;
  for (var dy: i32 = -1; dy <= 2; dy = dy + 1) {
    let wy_d = f32(dy) - f.y;
    for (var dx: i32 = -1; dx <= 2; dx = dx + 1) {
      let wx_d = f32(dx) - f.x;
      let w = lanczos2_weight(wx_d * wx_d + wy_d * wy_d);
      let s = load_clamped(base + vec2<i32>(dx, dy), max_c);
      accum = accum + s * w;
      wsum = wsum + w;
    }
  }
  var color = select(c00, accum / wsum, abs(wsum) > 1e-5);
  color = clamp(color, min_c, max_c_val);

  if ((u.flags & 2u) != 0u && u.sharpness > 0.0) {
    let n = load_clamped(base + vec2<i32>(0, -1), max_c).rgb;
    let s = load_clamped(base + vec2<i32>(0, 1), max_c).rgb;
    let e = load_clamped(base + vec2<i32>(1, 0), max_c).rgb;
    let w_px = load_clamped(base + vec2<i32>(-1, 0), max_c).rgb;
    let avg = (n + s + e + w_px) * 0.25;
    let luma_c = dot(max(color.rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    let luma_a = dot(max(avg, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    let contrast = abs(luma_c - luma_a) / (max(luma_c, luma_a) + 0.125);
    let sharp = clamp(u.sharpness, 0.0, 1.0) * 0.35 * (1.0 - contrast * 0.5);
    let sharpened = color.rgb + (color.rgb - avg) * sharp;
    color = vec4<f32>(clamp(sharpened, min_c.rgb, max_c_val.rgb), color.a);
  }

  if ((u.flags & 1u) != 0u) {
    color = vec4<f32>(clamp(color.rgb, vec3<f32>(0.0), vec3<f32>(65408.0)), 1.0);
  }
  return color;
}
)";

struct BindGroupKey {
    uint32_t src_texture_id = 0;
    uint8_t src_format = 0;
    bool operator==(const BindGroupKey& o) const noexcept {
        return src_texture_id == o.src_texture_id && src_format == o.src_format;
    }
};

struct BindGroupKeyHash {
    size_t operator()(const BindGroupKey& k) const noexcept {
        return (static_cast<size_t>(k.src_texture_id) << 8) ^ static_cast<size_t>(k.src_format);
    }
};

struct ScratchEntry {
    uint8_t format = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t texture_id = 0;
    uint64_t last_use = 0;
};

struct BindGroupEntry {
    uint32_t group_id = 0;
    uint64_t tick = 0;
};

struct DeviceCache {
    uint32_t vs = 0;
    uint32_t fs = 0;
    uint32_t group_layout = 0;
    uint32_t pipeline_layout = 0;
    uint32_t uniform_ring = 0;
    uint32_t uniform_cursor = 0;
    std::unordered_map<uint8_t, uint32_t> pipelines;
    std::unordered_map<BindGroupKey, BindGroupEntry, BindGroupKeyHash> bind_groups;
    std::deque<std::pair<uint64_t, BindGroupKey>> bg_lru;
    uint64_t bg_tick = 0;
    std::vector<ScratchEntry> scratch_textures;
    uint64_t scratch_tick = 0;
    bool logged_first = false;
};

struct GlobalState {
    std::mutex mutex;
    std::unordered_map<d3d12_guest::Device*, DeviceCache> devices;
    std::atomic<uint64_t> emitted{0};
    std::atomic<uint64_t> skipped{0};
    std::atomic<uint64_t> scratch_copies{0};
};

GlobalState& globals() {
    static GlobalState g;
    return g;
}

bool formats_copy_compatible(pso::WgpuTextureFormat a, pso::WgpuTextureFormat b) noexcept {
    if (a == b) {
        return true;
    }
    const pso::WgpuTextureFormat sib = pso::srgb_sibling(a);
    return sib != pso::WgpuTextureFormat::Undefined && sib == b;
}

bool is_float_sampleable(pso::WgpuTextureFormat f) noexcept {
    using F = pso::WgpuTextureFormat;
    switch (f) {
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
        case F::Rgb9e5Ufloat:
        case F::Rgb10a2Unorm:
        case F::Rg11b10Ufloat:
        case F::Rg32Float:
        case F::Rgba16Unorm:
        case F::Rgba16Snorm:
        case F::Rgba16Float:
        case F::Rgba32Float:
            return true;
        default:
            return false;
    }
}

}  // namespace

bool dispatch_upscale(const FfxDispatchDescUpscale& desc,
                      uint32_t /*context_flags*/,
                      uint32_t max_upscale_width,
                      uint32_t max_upscale_height) {
    auto& g = globals();
    const uint64_t list_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(desc.command_list));
    const uint64_t src_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(desc.color.resource));
    const uint64_t dst_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(desc.output.resource));
    if (list_va == 0u || src_va == 0u || dst_va == 0u) {
        g.skipped.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    auto list_arg = guest::com::InterfaceArg<d3d12_guest::IGraphicsCommandListHost>::resolve(list_va);
    auto src_arg = guest::com::InterfaceArg<d3d12_guest::IResourceHost>::resolve(src_va);
    auto dst_arg = guest::com::InterfaceArg<d3d12_guest::IResourceHost>::resolve(dst_va);
    if (!list_arg || !src_arg || !dst_arg) {
        g.skipped.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    auto* cmd_list = static_cast<d3d12_guest::CommandList*>(list_arg.get());
    auto* src = static_cast<d3d12_guest::Resource*>(src_arg.get());
    auto* dst = static_cast<d3d12_guest::Resource*>(dst_arg.get());
    d3d12_guest::Device* device = cmd_list->owner_device();
    if (device == nullptr || !cmd_list->is_open() || src->is_buffer() || dst->is_buffer() ||
        !src->has_gpu_texture() || !dst->has_gpu_texture()) {
        g.skipped.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    bridge::StateBridgeDevice& bridge = device->state_bridge();
    const uint32_t src_id = src->id();
    const uint32_t dst_id = dst->id();
    bridge::TextureInfo src_info{}, dst_info{};
    if (src_id == 0u || dst_id == 0u || !bridge.texture_info(src_id, &src_info) ||
        !bridge.texture_info(dst_id, &dst_info)) {
        g.skipped.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    if (src_info.dimension != GpuTextureDimension::Dim2D || dst_info.dimension != GpuTextureDimension::Dim2D ||
        src_info.sample_count != 1u || dst_info.sample_count != 1u ||
        src_info.width == 0u || src_info.height == 0u || dst_info.width == 0u || dst_info.height == 0u) {
        g.skipped.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const uint32_t features = bridge.options().features;
    pso::WgpuTextureFormat src_wgpu = src_info.created_format;
    if (src_wgpu == pso::WgpuTextureFormat::Undefined) {
        const auto m = pso::map_texture_format(static_cast<pso::DxgiFormat>(src->desc().Format),
                                               pso::FormatUsage::Sampled, features);
        if (m.supported()) {
            src_wgpu = m.format;
        }
    }
    if (!is_float_sampleable(src_wgpu)) {
        g.skipped.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    pso::WgpuTextureFormat dst_wgpu = dst_info.created_format;
    if (dst_wgpu == pso::WgpuTextureFormat::Undefined || !pso::is_color_renderable(dst_wgpu, features)) {
        const auto m = pso::map_texture_format(static_cast<pso::DxgiFormat>(dst->desc().Format),
                                               pso::FormatUsage::RenderTarget, features);
        if (!m.supported() || !pso::is_color_renderable(m.format, features)) {
            g.skipped.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        dst_wgpu = m.format;
    }

    const bool dst_attachable =
        (dst->desc().Flags & d3d12_guest::ResourceFlags::AllowRenderTarget) != 0u || dst_info.swapchain;
    const bool use_scratch_copy = (!dst_attachable && !dst_info.swapchain) || (src_id == dst_id);
    if (use_scratch_copy && dst_info.created_format != pso::WgpuTextureFormat::Undefined &&
        !formats_copy_compatible(dst_wgpu, dst_info.created_format)) {
        g.skipped.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const uint32_t render_w =
        desc.render_size.width != 0u ? std::min(desc.render_size.width, src_info.width) : src_info.width;
    const uint32_t render_h =
        desc.render_size.height != 0u ? std::min(desc.render_size.height, src_info.height) : src_info.height;
    const uint32_t raw_up_w =
        desc.upscale_size.width != 0u ? desc.upscale_size.width
                                      : (max_upscale_width != 0u ? max_upscale_width : dst_info.width);
    const uint32_t raw_up_h =
        desc.upscale_size.height != 0u ? desc.upscale_size.height
                                       : (max_upscale_height != 0u ? max_upscale_height : dst_info.height);
    const uint32_t out_w = std::min(raw_up_w, dst_info.width);
    const uint32_t out_h = std::min(raw_up_h, dst_info.height);

    // Pin resources, mark destination GPU-written (prevents CPU-memory upload from overwriting
    // upscaled texels when downstream shaders bind dst as SRV), and flush any active render pass.
    cmd_list->pin_object(src);
    cmd_list->pin_object(dst);
    device->note_texture_copy_destination(dst_id);
    dst->mark_gpu_written();
    cmd_list->mutable_bridge().prepare_external_pass();

    const uint8_t dst_fmt_code = static_cast<uint8_t>(dst_wgpu);
    const uint8_t src_fmt_code = static_cast<uint8_t>(src_wgpu);
    uint32_t pipeline_id = 0u;
    uint32_t uniform_ring_id = 0u;
    uint32_t uniform_offset = 0u;
    uint32_t bind_group_id = 0u;
    uint32_t scratch_texture_id = 0u;
    uint32_t evicted_scratch_id = 0u;
    std::vector<uint32_t> evicted_bg_ids;
    bool log_this = false;
    CommandEncoder setup;
    {
        std::lock_guard<std::mutex> lock(g.mutex);
        DeviceCache& cache = g.devices[device];
        if (cache.vs == 0u) {
            cache.vs = device->allocate_id();
            setup.create_shader_module(cache.vs, GpuShaderStage::Vertex, kUpscaleVs);
        }
        if (cache.fs == 0u) {
            cache.fs = device->allocate_id();
            setup.create_shader_module(cache.fs, GpuShaderStage::Fragment, kUpscaleFs);

            GpuBindGroupLayoutEntry entries[2] = {};
            entries[0].binding = 0u;
            entries[0].visibility = GpuShaderStageBits::Fragment;
            entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
            entries[0].binding_type = static_cast<uint8_t>(GpuTextureSampleType::UnfilterableFloat);
            entries[0].view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);

            entries[1].binding = 1u;
            entries[1].visibility = GpuShaderStageBits::Fragment;
            entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            entries[1].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
            entries[1].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
            entries[1].min_binding_size = sizeof(UpscaleUniforms);

            cache.group_layout = device->allocate_id();
            GpuCreateBindGroupLayoutPayload bgl{};
            bgl.id = cache.group_layout;
            bgl.entry_count = 2u;
            setup.emit_packet(GpuOpcode::CreateBindGroupLayout, &bgl, sizeof(bgl), entries, sizeof(entries));

            cache.pipeline_layout = device->allocate_id();
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = cache.pipeline_layout;
            pl.bind_group_layout_count = 1u;
            setup.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &cache.group_layout, sizeof(uint32_t));

            cache.uniform_ring = device->allocate_id();
            setup.create_buffer(cache.uniform_ring, GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst,
                                kUniformRingBytes);
        }

        uint32_t& pipe = cache.pipelines[dst_fmt_code];
        if (pipe == 0u) {
            pipe = device->allocate_id();
            GpuCreateRenderPipeline2Payload rp{};
            rp.id = pipe;
            rp.vs_module_id = cache.vs;
            rp.fs_module_id = cache.fs;
            rp.pipeline_layout_id = cache.pipeline_layout;
            rp.key.vs_shader = 1u;
            rp.key.ps_shader = 1u;
            rp.key.color_target_count = 1u;
            rp.key.color_targets[0].format = dst_fmt_code;
            rp.key.color_targets[0].write_mask = 0xFu;
            rp.key.primitive.topology = static_cast<uint8_t>(GpuPrimitiveTopology::TriangleList);
            rp.key.multisample.count = 1u;
            rp.key.multisample.mask = 0xFFFFFFFFu;
            setup.emit_packet(GpuOpcode::CreateRenderPipeline2, &rp, sizeof(rp));
        }
        pipeline_id = pipe;
        uniform_ring_id = cache.uniform_ring;
        const uint32_t slot = (cache.uniform_cursor++) % kUniformRingSlots;
        uniform_offset = slot * kUniformRingStride;

        // Cached bind group per (src_id, src_format), bounded LRU.
        const BindGroupKey bg_key{src_id, src_fmt_code};
        auto bg_it = cache.bind_groups.find(bg_key);
        if (bg_it != cache.bind_groups.end() && bridge.retired(src_id)) {
            evicted_bg_ids.push_back(bg_it->second.group_id);
            cache.bind_groups.erase(bg_it);
            bg_it = cache.bind_groups.end();
        }
        if (bg_it == cache.bind_groups.end()) {
            const uint32_t gid = device->allocate_id();
            GpuBindGroupEntry2 e[2] = {};
            e[0].binding = 0u;
            e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
            e[0].resource_id = src_id;
            e[0].view.format = 0u;  // texture's own created format
            e[0].view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
            e[0].view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
            e[0].view.base_mip_level = 0u;
            e[0].view.mip_level_count = 1u;
            e[0].view.base_array_layer = 0u;
            e[0].view.array_layer_count = 1u;

            e[1].binding = 1u;
            e[1].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            e[1].resource_id = cache.uniform_ring;
            e[1].offset = 0u;
            e[1].size = sizeof(UpscaleUniforms);

            GpuCreateBindGroup2Payload bg{};
            bg.id = gid;
            bg.layout_id = cache.group_layout;
            bg.entry_count = 2u;
            setup.emit_packet(GpuOpcode::CreateBindGroup2, &bg, sizeof(bg), e, sizeof(e));
            bg_it = cache.bind_groups.emplace(bg_key, BindGroupEntry{gid, 0u}).first;
        }
        bg_it->second.tick = ++cache.bg_tick;
        bind_group_id = bg_it->second.group_id;
        cache.bg_lru.emplace_back(bg_it->second.tick, bg_key);
        while (cache.bind_groups.size() > kMaxCachedBindGroups && !cache.bg_lru.empty()) {
            const auto [entry_tick, victim_key] = cache.bg_lru.front();
            cache.bg_lru.pop_front();
            const auto vit = cache.bind_groups.find(victim_key);
            if (vit == cache.bind_groups.end() || vit->second.tick != entry_tick || victim_key == bg_key) {
                continue;
            }
            evicted_bg_ids.push_back(vit->second.group_id);
            cache.bind_groups.erase(vit);
        }

        if (use_scratch_copy) {
            const uint64_t tick = ++cache.scratch_tick;
            for (ScratchEntry& e : cache.scratch_textures) {
                if (e.format == dst_fmt_code && e.width == dst_info.width && e.height == dst_info.height) {
                    e.last_use = tick;
                    scratch_texture_id = e.texture_id;
                    break;
                }
            }
            if (scratch_texture_id == 0u) {
                if (cache.scratch_textures.size() >= kMaxScratchTextures) {
                    auto victim = std::min_element(
                        cache.scratch_textures.begin(), cache.scratch_textures.end(),
                        [](const ScratchEntry& a, const ScratchEntry& b) { return a.last_use < b.last_use; });
                    evicted_scratch_id = victim->texture_id;
                    cache.scratch_textures.erase(victim);
                }
                scratch_texture_id = device->allocate_id();
                GpuCreateTexture2Payload ct{};
                ct.id = scratch_texture_id;
                ct.width = dst_info.width;
                ct.height = dst_info.height;
                ct.depth_or_layers = 1u;
                ct.mip_levels = 1u;
                ct.sample_count = 1u;
                ct.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
                ct.format = dst_fmt_code;
                ct.usage_flags = GpuTextureUsage::RenderAttachment | GpuTextureUsage::CopySrc;
                setup.emit_packet(GpuOpcode::CreateTexture2, &ct, sizeof(ct));
                cache.scratch_textures.push_back(
                    ScratchEntry{dst_fmt_code, dst_info.width, dst_info.height, scratch_texture_id, tick});
            }
        }

        if (!cache.logged_first) {
            cache.logged_first = true;
            log_this = true;
        }
    }

    if (!setup.empty()) {
        device->submit(setup);
    }
    if (evicted_scratch_id != 0u) {
        bridge.defer_destroy_resource(evicted_scratch_id);
    }
    for (const uint32_t old_bg : evicted_bg_ids) {
        bridge.defer_destroy_resource(old_bg);
    }

    UpscaleUniforms uniforms{};
    uniforms.render_w = static_cast<float>(render_w);
    uniforms.render_h = static_cast<float>(render_h);
    uniforms.output_w = static_cast<float>(out_w);
    uniforms.output_h = static_cast<float>(out_h);
    uniforms.jitter_x = std::isfinite(desc.jitter_offset.x) ? desc.jitter_offset.x : 0.0f;
    uniforms.jitter_y = std::isfinite(desc.jitter_offset.y) ? desc.jitter_offset.y : 0.0f;
    uniforms.sharpness = std::isfinite(desc.sharpness) ? std::clamp(desc.sharpness, 0.0f, 1.0f) : 0.0f;
    uniforms.flags = 0u;
    if (static_cast<pso::DxgiFormat>(dst->desc().Format) == pso::DxgiFormat::R9G9B9E5_SHAREDEXP) {
        uniforms.flags |= kFlagClampR9E5;
    }
    if (desc.enable_sharpening && uniforms.sharpness > 0.0f) {
        uniforms.flags |= kFlagEnableSharpening;
    }

    CommandEncoder& enc = cmd_list->mutable_encoder();
    enc.write_buffer(uniform_ring_id, uniform_offset, &uniforms, sizeof(uniforms));

    const uint32_t target_texture_id = use_scratch_copy ? scratch_texture_id : dst_id;
    GpuBeginRenderPassPayload pass{};
    pass.color_count = 1u;
    GpuRenderPassColorAttachment& c = pass.color[0];
    c.texture_id = (!use_scratch_copy && dst_info.swapchain) ? kGpuSwapchainTextureId : target_texture_id;
    c.load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    c.store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    c.view.format = dst_fmt_code;
    c.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    c.view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
    c.view.base_mip_level = 0u;
    c.view.mip_level_count = 1u;
    c.view.base_array_layer = 0u;
    c.view.array_layer_count = 1u;

    enc.emit_packet(GpuOpcode::BeginRenderPass, &pass, sizeof(pass));
    enc.set_pipeline(pipeline_id);
    const GpuSetBindGroup2Payload set{0u, bind_group_id, 1u, 0u};
    enc.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set), &uniform_offset, sizeof(uniform_offset));
    enc.draw(3u, 1u, 0u, 0u);
    enc.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0u);

    if (use_scratch_copy) {
        GpuCopyTexturePayload copy{};
        copy.dst_id = dst_id;
        copy.src_id = scratch_texture_id;
        copy.dst_mip = 0u;
        copy.src_mip = 0u;
        copy.dst_x = 0u;
        copy.dst_y = 0u;
        copy.dst_z = 0u;
        copy.src_x = 0u;
        copy.src_y = 0u;
        copy.src_z = 0u;
        copy.width = dst_info.width;
        copy.height = dst_info.height;
        copy.depth_or_layers = 1u;
        enc.emit_packet(kGpuOpcodeCopyTexture, &copy, sizeof(copy));
        bridge.note_encoder_resource_used(enc, scratch_texture_id);
        g.scratch_copies.fetch_add(1u, std::memory_order_relaxed);
    }

    bridge.note_encoder_resource_used(enc, src_id);
    bridge.note_encoder_resource_used(enc, dst_id);
    bridge.note_encoder_resource_used(enc, uniform_ring_id);
    bridge.note_encoder_resource_used(enc, bind_group_id);

    g.emitted.fetch_add(1u, std::memory_order_relaxed);
    if (log_this) {
        os::log("ffx_upscale: first GPU upscale pass emitted: tex " + std::to_string(src_id) + " (" +
                std::to_string(render_w) + "x" + std::to_string(render_h) + ", " +
                pso::texture_format_name(src_wgpu) + ") -> tex " + std::to_string(dst_id) + " (" +
                std::to_string(out_w) + "x" + std::to_string(out_h) + ", " +
                pso::texture_format_name(dst_wgpu) + (use_scratch_copy ? ", scratch-copy" : ", direct-rt") +
                ", sharp=" + (desc.enable_sharpening ? std::to_string(uniforms.sharpness) : std::string("off")) +
                ")");
    }
    return true;
}

void forget_device(d3d12_guest::Device* device) {
    if (device == nullptr) {
        return;
    }
    auto& g = globals();
    std::lock_guard<std::mutex> lock(g.mutex);
    g.devices.erase(device);
}

Stats stats() {
    auto& g = globals();
    return Stats{
        g.emitted.load(std::memory_order_relaxed),
        g.skipped.load(std::memory_order_relaxed),
        g.scratch_copies.load(std::memory_order_relaxed),
    };
}

void reset_stats() {
    auto& g = globals();
    g.emitted.store(0u, std::memory_order_relaxed);
    g.skipped.store(0u, std::memory_order_relaxed);
    g.scratch_copies.store(0u, std::memory_order_relaxed);
}

float upscale_ratio_for_quality_mode(uint32_t quality_mode) noexcept {
    switch (quality_mode) {
        case 0u:  // FFX_UPSCALE_QUALITY_MODE_NATIVEAA
            return 1.0f;
        case 1u:  // FFX_UPSCALE_QUALITY_MODE_QUALITY
            return 1.5f;
        case 2u:  // FFX_UPSCALE_QUALITY_MODE_BALANCED
            return 1.7f;
        case 3u:  // FFX_UPSCALE_QUALITY_MODE_PERFORMANCE
            return 2.0f;
        case 4u:  // FFX_UPSCALE_QUALITY_MODE_ULTRA_PERFORMANCE
            return 3.0f;
        default:
            return 0.0f;
    }
}

float halton_value(int32_t index, int32_t base) noexcept {
    if (index <= 0 || base <= 1) {
        return 0.0f;
    }
    float f = 1.0f;
    float r = 0.0f;
    int32_t cur = index;
    while (cur > 0) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(cur % base);
        cur /= base;
    }
    return r;
}

}  // namespace playgta6::gpu::ffx_upscale
