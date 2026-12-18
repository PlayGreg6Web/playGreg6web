#include "gpu/state_bridge.h"
#include "gpu/state_bridge_mesh_indirect.h"
#include "gpu/ro_pack_cap.h"
#include "gpu/ro_pack_direct.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <utility>

#include "gpu/bind_group_trace.h"
#include "gpu/bind_group_create_log.h"
#include "gpu/cube_array_heap.h"
#include "gpu/tex_bank_heap.h"
#include "gpu/depth_twin_helpers.h"
#include "gpu/dyn_index_join.h"
#include "gpu/empty_pass_elision.h"
#include "gpu/int_storage_redirect.h"
#include "gpu/root_descriptor_reloc.h"
#include "gpu/stage_reflection.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/descriptor_words.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/indirect_writer_trace.h"

namespace playgta6::gpu::bridge {

// =====================================================================================================
// Seam: the three type families must agree wherever values cross without conversion.
// =====================================================================================================

static_assert(static_cast<uint32_t>(d3d::BindResourceKind::Buffer) == static_cast<uint32_t>(GpuBindResourceType::Buffer));
static_assert(static_cast<uint32_t>(d3d::BindResourceKind::TextureView) ==
              static_cast<uint32_t>(GpuBindResourceType::TextureView));
static_assert(static_cast<uint32_t>(d3d::BindResourceKind::Sampler) == static_cast<uint32_t>(GpuBindResourceType::Sampler));
static_assert(d3d::DsvFlags::ReadOnlyDepth == pso::D3D12DsvFlags::ReadOnlyDepth);
static_assert(d3d::DsvFlags::ReadOnlyStencil == pso::D3D12DsvFlags::ReadOnlyStencil);
static_assert(d3d::WebGpuStage::Vertex == GpuShaderStageBits::Vertex);
static_assert(d3d::WebGpuStage::Fragment == GpuShaderStageBits::Fragment);
static_assert(d3d::WebGpuStage::Compute == GpuShaderStageBits::Compute);
static_assert(static_cast<uint8_t>(pso::WgpuLoadOp::Load) == static_cast<uint8_t>(GpuLoadOp::Load));
static_assert(static_cast<uint8_t>(pso::WgpuLoadOp::Clear) == static_cast<uint8_t>(GpuLoadOp::Clear));
static_assert(static_cast<uint8_t>(pso::WgpuStoreOp::Store) == static_cast<uint8_t>(GpuStoreOp::Store));
static_assert(static_cast<uint8_t>(pso::WgpuStoreOp::Discard) == static_cast<uint8_t>(GpuStoreOp::Discard));
static_assert(static_cast<uint8_t>(pso::WgpuTextureAspect::DepthOnly) == static_cast<uint8_t>(GpuTextureAspect::DepthOnly));
static_assert(static_cast<uint8_t>(pso::WgpuTextureAspect::StencilOnly) ==
              static_cast<uint8_t>(GpuTextureAspect::StencilOnly));
static_assert(sizeof(GpuRenderPipelineKey) == sizeof(pso::GraphicsPipelineKey));
static_assert(sizeof(GpuComputePipelineKey) == sizeof(pso::ComputePipelineKey));
static_assert(pso::kD3D12SimultaneousRenderTargetCount == kGpuMaxColorAttachments);
static_assert(static_cast<uint32_t>(pso::D3D12ComparisonFunc::Always) == 8);  // D3D12_COMPARISON_FUNC

namespace {

constexpr uint32_t kRootConstantAlignment = 256;  // minUniformBufferOffsetAlignment (default limit)
constexpr uint64_t kFnv1aOffsetBasis64 = 0xcbf29ce484222325ull;
constexpr uint64_t kFnv1aPrime64 = 0x100000001b3ull;

uint32_t align_up(uint32_t value, uint32_t alignment) noexcept {
    return (value + alignment - 1u) / alignment * alignment;
}

float canonical_finite_float(float value) noexcept {
    if (!std::isfinite(value) || value == 0.0f) {
        return 0.0f;
    }
    return value;
}

uint32_t canonical_finite_bits(float value) noexcept {
    const float clean = canonical_finite_float(value);
    uint32_t bits = 0;
    std::memcpy(&bits, &clean, sizeof(bits));
    return bits;
}

uint32_t mip_extent(uint32_t extent, uint32_t mip) noexcept {
    return mip >= 32 ? 1u : std::max(1u, extent >> mip);
}

uint8_t texture_format_code(pso::DxgiFormat format, pso::FormatUsage usage, uint32_t features,
                            pso::WgpuTextureAspect* aspect) {
    const pso::TextureFormatMapping m = pso::map_texture_format(format, usage, features);
    if (aspect != nullptr) {
        *aspect = m.aspect;
    }
    return static_cast<uint8_t>(m.format);
}

uint64_t hash_shader_binding(uint64_t seed, const d3d::ShaderBinding& b) noexcept {
    uint64_t h = hash_combine64(seed, b.binding);
    h = hash_combine64(h, (static_cast<uint64_t>(b.register_class) << 32) | b.shader_register);
    h = hash_combine64(h, (uint64_t{b.register_space} << 32) | (b.root_constants ? 1u : 0u) |
                              (b.inline_sampler ? 2u : 0u) | (b.allow_any_readonly_buffer ? 4u : 0u) |
                              (b.root_len_phase ? 8u : 0u) | (b.cube_array_lut ? 16u : 0u) | (b.sbuf_stride_table ? 32u : 0u) |
                              (static_cast<uint64_t>(b.heap) << 8) |
                              (static_cast<uint64_t>(b.heap_index_source) << 16) |
                              (static_cast<uint64_t>(b.unresolved_reason) << 24));
    if (b.root_constants_dword_offset != 0) h = hash_combine64(h, b.root_constants_dword_offset);
    h = hash_combine64(h, (uint64_t{b.heap_index_parameter} << 32) | b.heap_index_dword);
    h = hash_combine64(h, (uint64_t{b.heap_shift} << 32) | b.cb_table_slot);
    h = hash_combine64(h, (uint64_t{b.cb_byte_offset} << 32) | b.cb_bit_offset);
    h = hash_combine64(h, (uint64_t{b.cb_mask} << 32) | b.heap_stride);
    if (b.cb_index_stride != 0) {
        h = hash_combine64(h, (uint64_t{b.cb_index_parameter} << 32) | b.cb_index_dword);
        h = hash_combine64(h, b.cb_index_stride);
    }
    if (b.cb_outer_stride != 0) {
        h = hash_combine64(h, (uint64_t{b.cb_outer_parameter} << 32) | b.cb_outer_table_slot);
        h = hash_combine64(h, (uint64_t{b.cb_outer_byte_offset} << 32) | b.cb_outer_stride);
    }
    h = hash_combine64(h, (uint64_t{b.array_size} << 32) | b.array_index);
    h = hash_combine64(h, (uint64_t{b.table_parameter} << 32) | b.table_slot);
    if (b.index_chain != 0) {
        h = hash_combine64(h, b.index_chain);
    }
    if (b.inline_sampler) {
        h = hash_combine64(h, fnv1a_hash64(&b.sampler, sizeof(b.sampler)));
    }
    return h;
}

}  // namespace

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t fnv1a_hash64(const void* data, size_t size, uint64_t seed) noexcept {
    uint64_t h = seed;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= kFnv1aPrime64;
    }
    return h;
}

uint64_t hash_combine64(uint64_t seed, uint64_t value) noexcept {
    return splitmix64(seed ^ (splitmix64(value) + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2)));
}

uint64_t hash_sampler_payload(const GpuCreateSampler2Payload& payload) noexcept {
    const StateBridgeDevice::SamplerKey key = StateBridgeDevice::make_sampler_key(payload);
    return splitmix64(fnv1a_hash64(&key, sizeof(key)));
}

uint64_t hash_view_record(const ViewRecord& record) noexcept {
    const StateBridgeDevice::ViewKey key = StateBridgeDevice::make_view_key(record);
    return splitmix64(fnv1a_hash64(&key, sizeof(key)));
}

uint64_t hash_render_pipeline_key(const GpuRenderPipelineKey& key) noexcept {
    return splitmix64(fnv1a_hash64(&key, sizeof(key)));
}

pso::WgpuIndexFormat to_wgpu_index_format(GpuIndexFormat format) noexcept {
    return format == GpuIndexFormat::Uint32 ? pso::WgpuIndexFormat::Uint32 : pso::WgpuIndexFormat::Uint16;
}

GpuPrimitiveTopology to_gpu_primitive_topology(pso::D3DPrimitiveTopology topology, bool* exact) noexcept {
    const pso::TopologyMapping tm = pso::map_primitive_topology(topology);
    if (exact != nullptr) {
        *exact = (tm.diagnostics == 0);
    }
    return static_cast<GpuPrimitiveTopology>(tm.topology);
}

bool is_strip_topology(GpuPrimitiveTopology topology) noexcept {
    return topology == GpuPrimitiveTopology::TriangleStrip || topology == GpuPrimitiveTopology::LineStrip;
}

bool is_strip_topology(pso::WgpuPrimitiveTopology topology) noexcept {
    return topology == pso::WgpuPrimitiveTopology::TriangleStrip ||
           topology == pso::WgpuPrimitiveTopology::LineStrip;
}

pso::WgpuIndexFormat resolve_strip_index_format(pso::WgpuPrimitiveTopology topology,
                                                pso::WgpuIndexFormat bound_index_format,
                                                pso::D3D12IndexBufferStripCutValue strip_cut) noexcept {
    if (!is_strip_topology(topology)) {
        return pso::WgpuIndexFormat::Undefined;
    }
    if (bound_index_format == pso::WgpuIndexFormat::Uint16 || bound_index_format == pso::WgpuIndexFormat::Uint32) {
        return bound_index_format;
    }
    switch (strip_cut) {
    case pso::D3D12IndexBufferStripCutValue::Value0xFFFF: return pso::WgpuIndexFormat::Uint16;
    case pso::D3D12IndexBufferStripCutValue::Value0xFFFFFFFF: return pso::WgpuIndexFormat::Uint32;
    default: return pso::WgpuIndexFormat::Undefined;
    }
}

float sanitize_depth_bias_float(float value) noexcept {
    return canonical_finite_float(value);
}

uint32_t sanitize_depth_bias_bits(float value) noexcept {
    return canonical_finite_bits(value);
}

// Pipeline-key sanitization, texture/view format resolution, and sampler conversion helpers live in
// runtime/gpu/state_bridge_format_helpers.cpp.

// =====================================================================================================
// StateBridgeDevice
// =====================================================================================================

StateBridgeDevice::StateBridgeDevice(d3d::DescriptorHeapRegistry& heaps,
                                     BridgeOptions options,
                                     const d3d::ResourceStateRegistry* resource_states)
    : heaps_(heaps),
      options_(std::move(options)),
      resource_states_(resource_states),
      ro_pack_pool_(ro_pack::effective_pool_config(options_.ro_pack_pool)),
      st_spill_pool_(options_.st_spill_pool),
      bind_group_budget_(options_.max_live_bind_groups.value_or(gpu::default_bind_group_budget_from_env())),
      uav_draw_targets_(options_.max_uav_dummy_targets) {
    if (!options_.id_allocator) {
        auto counter = std::make_shared<std::atomic<uint32_t>>(1u);
        options_.id_allocator = [counter] { return counter->fetch_add(1u, std::memory_order_relaxed); };
    }
    options_.root_constant_ring_bytes =
        std::max(align_up(options_.root_constant_ring_bytes, kRootConstantAlignment), kRootConstantAlignment);
    pso::PipelineCacheOptions cache_options;
    cache_options.eviction = options_.pipeline_cache_eviction;
    cache_options.id_allocator = options_.id_allocator;
    pipeline_cache_ = std::make_unique<pso::PipelineCache>(std::move(cache_options));
}

namespace {
std::atomic<uint64_t> g_live_views{0};
std::atomic<uint64_t> g_live_samplers{0};
std::atomic<uint64_t> g_live_command_lists{0};

void adjust_gauge(std::atomic<uint64_t>& gauge, size_t& tracked, size_t now) noexcept {
    if (now >= tracked) {
        gauge.fetch_add(now - tracked, std::memory_order_relaxed);
    } else {
        gauge.fetch_sub(tracked - now, std::memory_order_relaxed);
    }
    tracked = now;
}
}  // namespace

BridgeLiveCounts bridge_live_counts() noexcept {
    BridgeLiveCounts c;
    c.interned_views = g_live_views.load(std::memory_order_relaxed);
    c.samplers = g_live_samplers.load(std::memory_order_relaxed);
    c.cached_bind_groups = d3d::descriptor_live_counts().cached_bind_groups;
    c.command_lists = g_live_command_lists.load(std::memory_order_relaxed);
    return c;
}

StateBridgeDevice::~StateBridgeDevice() {
    uav_draw_targets_.reset([](uint32_t) {});
    rt_arena::clear_report_provider(this);
    adjust_gauge(g_live_views, views_tracked_, 0);
    adjust_gauge(g_live_samplers, samplers_tracked_, 0);
}

void StateBridgeDevice::register_texture(uint32_t resource_id, const TextureInfo& info) {
    const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::TextureReplaced);
    bool replaced = false;
    bool affects_cube_heap = info.depth_or_array_size >= 6u;
    uint32_t kept_floor = 0;
    uint32_t kept_offset = 0;
    {
        std::unique_lock lock(resources_mutex_);
        if (auto it = textures_.find(resource_id); it != textures_.end()) {
            const TextureInfo& old = it->second;
            affects_cube_heap = affects_cube_heap || old.depth_or_array_size >= 6u;
            replaced = old.format != info.format || old.width != info.width || old.height != info.height ||
                       old.depth_or_array_size != info.depth_or_array_size || old.mip_levels != info.mip_levels ||
                       old.dimension != info.dimension;
            kept_floor = replaced ? 0u : old.resident_mip_floor;
            kept_offset = replaced ? 0u : old.host_mip_offset;
            if (it->second.gpu_va != 0 && it->second.gpu_va != info.gpu_va) {
                textures_by_va_.remove(it->second.gpu_va, resource_id);
            }
        }
        TextureInfo& stored = textures_[resource_id];
        stored = info;
        if (stored.resident_mip_floor == 0) {
            stored.resident_mip_floor = kept_floor;  // the same texture registered again keeps its held levels
        }
        if (stored.host_mip_offset == 0) {
            stored.host_mip_offset = kept_offset;
        }
        if (stored.resident_mip_floor != 0 || stored.host_mip_offset != 0) {
            has_mip_offset_or_floor_.store(true, std::memory_order_release);
        }
        retired_resources_.erase(resource_id);
        if (info.gpu_va != 0) {
            textures_by_va_.add_or_promote(info.gpu_va, resource_id);
        }
    }
    if (affects_cube_heap) cube_array_heap::CubeHeapRegistry::global().invalidate_placed_scan();
    if (info.depth_or_array_size > 1u) tex_bank_heap::TexBankHeapRegistry::global().invalidate_placed_scan();
    if (replaced) {
        retire_epoch_.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard vlock(views_mutex_);
            if (depth_textures_.erase(resource_id) != 0) {
                depth_textures_count_.store(depth_textures_.size(), std::memory_order_release);
            }
        }
        std::vector<uint32_t> retired_shared;
        invalidate_shared_bind_groups_for_resources(std::span<const uint32_t>(&resource_id, 1), &retired_shared);
        for (const uint32_t bg_id : retired_shared) {
            defer_destroy_resource(bg_id);
        }
        const std::vector<uint32_t> retired_intermediates =
            retire_intermediates(resource_id);  // a new description: intermediates of the old one are stale
        if (!retired_intermediates.empty()) {
            notify_bridges_invalidated(retired_intermediates, {});
        }
    }
}

bool StateBridgeDevice::retired(uint32_t resource_id) const {
    if (retire_epoch_.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::shared_lock lock(resources_mutex_);
    return !retired_resources_.empty() && retired_resources_.count(resource_id) != 0;
}

bool StateBridgeDevice::any_retired_resources(std::span<const uint32_t> resource_ids) const {
    if (resource_ids.empty() || retire_epoch_.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::shared_lock lock(resources_mutex_);
    if (retired_resources_.empty()) {
        return false;
    }
    for (const uint32_t id : resource_ids) {
        if (id != 0 && retired_resources_.count(id) != 0) {
            return true;
        }
    }
    return false;
}

uint32_t StateBridgeDevice::texture_at(uint64_t gpu_va, uint32_t desired_dxgi_format,
                                       uint32_t desired_view_dimension) const {
    std::shared_lock lock(resources_mutex_);
    return textures_by_va_.find_best(gpu_va, desired_dxgi_format, desired_view_dimension,
                                     [this](uint32_t id, uint32_t* out_dxgi, GpuTextureDimension* out_dim,
                                            uint32_t* out_samples) {
                                         const auto it = textures_.find(id);
                                         if (it == textures_.end()) {
                                             return false;
                                         }
                                         *out_dxgi = static_cast<uint32_t>(it->second.format);
                                         *out_dim = it->second.dimension;
                                         *out_samples = it->second.sample_count;
                                         return true;
                                     });
}

void StateBridgeDevice::register_buffer(uint32_t resource_id, uint64_t gpu_va, uint64_t byte_size,
                                        uint64_t allocated_size) {
    std::unique_lock lock(resources_mutex_);
    const uint64_t next_alloc = std::max(byte_size, allocated_size);
    bool replaced = false;
    if (auto it = buffer_va_.find(resource_id); it != buffer_va_.end()) {
        const auto ait = buffer_allocated_.find(resource_id);
        replaced = (it->second != gpu_va) || (ait != buffer_allocated_.end() && ait->second != next_alloc);
        erase_buffer_va_locked(it->second, resource_id);
    }
    buffers_by_va_[gpu_va].emplace_back(resource_id, byte_size);
    retired_resources_.erase(resource_id);
    buffer_va_[resource_id] = gpu_va;
    buffer_allocated_[resource_id] = next_alloc;
    if (replaced) {
        retire_epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
}

void StateBridgeDevice::erase_buffer_va_locked(uint64_t gpu_va, uint32_t resource_id) {
    auto it = buffers_by_va_.find(gpu_va);
    if (it == buffers_by_va_.end()) {
        return;
    }
    auto& live = it->second;
    live.erase(std::remove_if(live.begin(), live.end(), [&](const auto& e) { return e.first == resource_id; }),
               live.end());
    if (live.empty()) {
        buffers_by_va_.erase(it);
    }
}

uint64_t StateBridgeDevice::buffer_allocated_size(uint32_t resource_id) const {
    std::shared_lock lock(resources_mutex_);
    auto it = buffer_allocated_.find(resource_id);
    return it != buffer_allocated_.end() ? it->second : 0;
}

uint64_t StateBridgeDevice::buffer_gpu_va(uint32_t resource_id) const {
    std::shared_lock lock(resources_mutex_);
    auto it = buffer_va_.find(resource_id);
    return it != buffer_va_.end() ? it->second : 0;
}

void StateBridgeDevice::unregister_resource(uint32_t resource_id) {
    unregister_resources(std::span<const uint32_t>(&resource_id, 1));
}

void StateBridgeDevice::unregister_resources(std::span<const uint32_t> resource_ids) {
    const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::Invalidate);
    dyn_heap::DeviceState* dyn = nullptr;
    {
        std::lock_guard lock(objects_mutex_);
        dyn = dyn_heap_.get();
    }
    if (dyn != nullptr) {
        dyn->forget(resource_ids);
    }
    std::vector<uint32_t> invalidated_resources;
    std::vector<uint32_t> invalidated_views;
    unregister_resources_quiet(resource_ids, &invalidated_resources, &invalidated_views);
    notify_bridges_invalidated(invalidated_resources, invalidated_views);
}

void StateBridgeDevice::unregister_resources_quiet(std::span<const uint32_t> resource_ids,
                                                   std::vector<uint32_t>* invalidated_resources,
                                                   std::vector<uint32_t>* invalidated_views) {
    std::vector<uint32_t> ids;
    ids.reserve(resource_ids.size());
    for (const uint32_t id : resource_ids) {
        if (id != 0) {
            ids.push_back(id);
        }
    }
    if (ids.empty()) {
        return;
    }
    // Each lock once and each object map walked once for the whole batch (#2419): an LRU reclaim
    // unregisters up to a few thousand textures, and a walk of every map per texture was its cost.
    bool retired_cube_texture = false, retired_any_texture = false;
    {
        std::unique_lock lock(resources_mutex_);
        for (const uint32_t resource_id : ids) {
            bool known = false;
            if (auto it = textures_.find(resource_id); it != textures_.end()) {
                retired_any_texture = true;
                if (it->second.depth_or_array_size >= 6u) retired_cube_texture = true;
                textures_by_va_.remove(it->second.gpu_va, resource_id);
                textures_.erase(it);
                known = true;
            }
            if (auto it = buffer_va_.find(resource_id); it != buffer_va_.end()) {
                erase_buffer_va_locked(it->second, resource_id);
                buffer_va_.erase(it);
                known = true;
            }
            buffer_allocated_.erase(resource_id);
            if (known) {
                prune::StateBridgePruner::record_retired_locked(*this, resource_id);
                retire_epoch_.fetch_add(1, std::memory_order_acq_rel);
            }
        }
    }
    if (retired_cube_texture) {
        cube_array_heap::CubeHeapRegistry::global().invalidate_placed_scan();
        tex_bank_heap::TexBankHeapRegistry::global().invalidate_placed_scan();
    }
    {
        std::lock_guard lock(retire_mutex_);
        for (const uint32_t resource_id : ids) {
            resource_last_use_.erase(resource_id);
        }
    }
    for (const uint32_t resource_id : ids) {
        const std::vector<uint32_t> retired_views = retire_views(resource_id);
        invalidated_views->insert(invalidated_views->end(), retired_views.begin(), retired_views.end());
    }
    const std::vector<uint32_t> retired_intermediates = retire_intermediates(std::span<const uint32_t>(ids));
    std::vector<uint32_t> retired_reloc_homes;
    if (storage_home_reloc_.live_count() != 0u) {
        for (const uint32_t resource_id : ids) {
            storage_home_reloc_.invalidate_origin(resource_id, &retired_reloc_homes);
        }
        if (!retired_reloc_homes.empty()) {
            ids.insert(ids.end(), retired_reloc_homes.begin(), retired_reloc_homes.end());
            for (const uint32_t home_id : retired_reloc_homes) {
                defer_destroy_resource(home_id);
            }
        }
    }
    {
        // G66: ExecuteIndirect clamp & root-constant bind groups over the buffer.
        const std::unordered_set<uint32_t> id_set(ids.begin(), ids.end());
        const std::unordered_set<uint32_t> intermediate_set(retired_intermediates.begin(),
                                                            retired_intermediates.end());
        const auto gone = [&](uint32_t id) { return id_set.count(id) != 0; };
        std::vector<uint32_t> stale;
        {
            std::lock_guard lock(objects_mutex_);
            for (auto it = indirect_groups_.begin(); it != indirect_groups_.end();) {
                if (gone(it->first.first) || gone(it->first.second)) {
                    stale.push_back(it->second.id);
                    it = indirect_groups_.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = indirect_constants_groups_.begin(); it != indirect_constants_groups_.end();) {
                if (gone(it->first.args) || gone(it->first.count)) {
                    stale.push_back(it->second.id);
                    it = indirect_constants_groups_.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = ro_pack_copy_groups_.begin(); it != ro_pack_copy_groups_.end();) {
                if (gone(it->first.first) || gone(it->first.second)) {
                    stale.push_back(it->second.id);
                    it = ro_pack_copy_groups_.erase(it);
                } else {
                    ++it;
                }
            }
            runtime_group3_cache_.erase_if(
                [&](const RuntimeGroup3BindGroupKey& k) { return gone(k.ro_buffer_id) || gone(k.st_buffer_id); },
                &stale);
            for (auto it = st_spill_clear_groups_.begin(); it != st_spill_clear_groups_.end();) {
                if (gone(it->first)) {
                    stale.push_back(it->second.id);
                    it = st_spill_clear_groups_.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = st_spill_scatter_groups_.begin(); it != st_spill_scatter_groups_.end();) {
                const uint32_t dst = it->first.dst_texture;
                if (gone(it->first.spill_buffer) || gone(dst) || intermediate_set.count(dst) != 0) {
                    stale.push_back(it->second.id);
                    it = st_spill_scatter_groups_.erase(it);
                } else {
                    ++it;
                }
            }
            if (uav_clear_) {
                uav_clear_->retire(gone, &stale);
            }
        }
        for (const uint32_t id : stale) {
            defer_destroy_resource(id);
        }
    }
    invalidated_resources->insert(invalidated_resources->end(), ids.begin(), ids.end());
    invalidated_resources->insert(invalidated_resources->end(), retired_intermediates.begin(),
                                  retired_intermediates.end());
    prune::StateBridgePruner::on_unregister_batch(*this);
}

void StateBridgeDevice::attach_bridge(CommandListBridge* bridge) {
    if (bridge == nullptr) {
        return;
    }
    std::lock_guard lock(bridges_mutex_);
    bridges_.push_back(bridge);
}

void StateBridgeDevice::detach_bridge(CommandListBridge* bridge) {
    std::lock_guard lock(bridges_mutex_);
    bridges_.erase(std::remove(bridges_.begin(), bridges_.end(), bridge), bridges_.end());
}

void StateBridgeDevice::notify_bridges_invalidated(std::span<const uint32_t> resource_ids,
                                                   std::span<const uint32_t> view_ids) {
    if (resource_ids.empty() && view_ids.empty()) {
        return;
    }
    std::vector<uint32_t> retired_bgs;
    invalidate_shared_bind_groups_for_resources(resource_ids, &retired_bgs);
    {
        std::lock_guard lock(bridges_mutex_);
        for (CommandListBridge* b : bridges_) {
            if (!b->try_invalidate_immediately(resource_ids, view_ids, &retired_bgs)) {
                b->queue_invalidation(resource_ids, view_ids);
            }
        }
    }
    for (const uint32_t bg_id : retired_bgs) {
        defer_destroy_resource(bg_id);
    }
}

size_t StateBridgeDevice::device_shared_bind_group_count() const {
    std::lock_guard lock(shared_bg_mutex_);
    return device_shared_groups_.size();
}

size_t StateBridgeDevice::warm_shared_bind_group_count() const {
    std::lock_guard lock(shared_bg_mutex_);
    return warm_shared_count_;
}

size_t StateBridgeDevice::cached_bind_group_plan_count() const {
    std::lock_guard lock(plan_cache_->mutex);
    return plan_cache_->entries.size();
}

size_t StateBridgeDevice::cached_mesh_draw_state_count() const {
    std::lock_guard lock(mesh_draw_state_cache_->mutex);
    return mesh_draw_state_cache_->entries.size();
}

void StateBridgeDevice::compact_device_shared_links_locked() {
    for (auto it = device_shared_by_resource_.begin(); it != device_shared_by_resource_.end();) {
        std::vector<uint32_t>& ids = it->second;
        ids.erase(std::remove_if(ids.begin(), ids.end(),
                                 [&](uint32_t bg_id) {
                                     return device_shared_groups_.find(bg_id) == device_shared_groups_.end();
                                 }),
                  ids.end());
        if (ids.empty()) {
            it = device_shared_by_resource_.erase(it);
        } else {
            prune::trim_vector_capacity(ids, prune::kSharedVecCapTrimFloor);
            ++it;
        }
    }
    stale_shared_resource_links_ = 0;
    prune_state_.stale_shared_links.store(0u, std::memory_order_relaxed);
}

void StateBridgeDevice::compact_warm_shared_lru_locked() {
    std::deque<std::pair<uint64_t, uint32_t>> kept;
    for (const auto& [tick, id] : warm_shared_lru_) {
        const auto it = device_shared_groups_.find(id);
        if (it != device_shared_groups_.end() && it->second.in_warm && it->second.warm_tick == tick &&
            it->second.refs == 0) {
            kept.emplace_back(tick, id);
        }
    }
    warm_shared_lru_.swap(kept);
}

void StateBridgeDevice::erase_device_shared_group_locked(uint32_t id, bool was_evicted, bool defer_untrack) {
    const auto it = device_shared_groups_.find(id);
    if (it == device_shared_groups_.end()) {
        return;
    }
    if (!defer_untrack) {
        bind_group_budget_.untrack(id, was_evicted);
    }
    if (const auto c = device_shared_by_content_.find(it->second.hash);
        c != device_shared_by_content_.end() && c->second == id) {
        device_shared_by_content_.erase(c);
    }
    for (const uint32_t rid : it->second.resource_ids) {
        const auto rit = device_shared_by_resource_.find(rid);
        if (rit == device_shared_by_resource_.end()) {
            continue;
        }
        std::vector<uint32_t>& ids = rit->second;
        if (ids.size() <= 32) {
            for (size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] == id) {
                    ids[i] = ids.back();
                    ids.pop_back();
                    break;
                }
            }
            if (ids.empty()) {
                device_shared_by_resource_.erase(rit);
            }
        } else {
            ++stale_shared_resource_links_;
            prune_state_.stale_shared_links.store(stale_shared_resource_links_, std::memory_order_relaxed);
        }
    }
    device_shared_groups_.erase(it);
    if (device_shared_groups_.empty()) {
        device_shared_by_content_.clear();
        device_shared_by_resource_.clear();
        warm_shared_lru_.clear();
        warm_shared_count_ = 0;
        stale_shared_resource_links_ = 0;
        prune_state_.stale_shared_links.store(0u, std::memory_order_relaxed);
    } else if (stale_shared_resource_links_ > device_shared_groups_.size() * 2 + 256) {
        compact_device_shared_links_locked();
    }
}

uint32_t StateBridgeDevice::create_or_acquire_shared_bind_group(uint64_t content_hash, uint32_t layout_id,
                                                                uint32_t flags,
                                                                std::span<const GpuBindGroupEntry2> entries,
                                                                bool allow_warm, bool* out_shared,
                                                                CommandEncoder& fallback, bool skip_budget_touch,
                                                                bool* out_pinned) {
    const uint32_t entry_bytes = static_cast<uint32_t>(entries.size() * sizeof(GpuBindGroupEntry2));
    // A live group with this content gets one more reference (0 if there is none).
    auto acquire_locked = [&]() -> uint32_t {
        const auto it = device_shared_by_content_.find(content_hash);
        if (it == device_shared_by_content_.end()) {
            return 0;
        }
        const auto sit = device_shared_groups_.find(it->second);
        if (sit == device_shared_groups_.end() || sit->second.retired || sit->second.layout_id != layout_id ||
            sit->second.flags != flags || sit->second.entries.size() != entries.size() ||
            (entry_bytes != 0 && std::memcmp(sit->second.entries.data(), entries.data(), entry_bytes) != 0)) {
            return 0;
        }
        if (sit->second.in_warm) {
            sit->second.in_warm = false;
            if (warm_shared_count_ > 0) {
                --warm_shared_count_;
            }
        }
        if (!allow_warm) {
            sit->second.allow_warm = false;
        }
        ++sit->second.refs;
        return it->second;
    };
    uint32_t hit_id = 0;
    {
        std::lock_guard lock(shared_bg_mutex_);
        hit_id = acquire_locked();
    }
    if (hit_id != 0) {
        if (!skip_budget_touch) {
            bind_group_budget_.touch_if_unpinned(hit_id);
        }
        if (out_shared != nullptr) {
            *out_shared = true;
        }
        if (out_pinned != nullptr) {
            *out_pinned = false;
        }
        return hit_id;
    }
    // The create is emitted without shared_bg_mutex_: defer_device_object takes the Device's
    // submit_mutex_, and the chain submit_mutex_ (emit_locked) -> texture LRU lock (reclaim) ->
    // bridges_mutex_ (enforce_bind_group_budget) -> shared_bg_mutex_ closed a four-thread deadlock
    // that stopped every frame (#2419). The id is published only after its create is registered.
    GpuCreateBindGroup2Payload header{};
    header.id = allocate_id();
    header.layout_id = layout_id;
    header.entry_count = static_cast<uint32_t>(entries.size());
    header.flags = flags;
    emit_device_object(header.id, fallback, [&](CommandEncoder& dst) {
        dst.emit_packet(GpuOpcode::CreateBindGroup2, &header, sizeof(header), entries.data(), entry_bytes);
    });
    std::unique_lock lock(shared_bg_mutex_);
    if (const uint32_t id = acquire_locked(); id != 0) {
        // Another thread published the same content meanwhile: use its group and drop ours (the
        // DestroyResource also drops a create that is still deferred), outside shared_bg_mutex_.
        lock.unlock();
        if (!skip_budget_touch) {
            bind_group_budget_.touch_if_unpinned(id);
        }
        const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::SharedDuplicate);
        defer_destroy_resource(header.id);
        if (out_shared != nullptr) {
            *out_shared = true;
        }
        if (out_pinned != nullptr) {
            *out_pinned = false;
        }
        return id;
    }
    DeviceSharedBindGroup& s = device_shared_groups_[header.id];
    s.hash = content_hash;
    s.refs = 1;
    s.layout_id = layout_id;
    s.flags = flags;
    s.allow_warm = allow_warm;
    s.retired = false;
    s.in_warm = false;
    s.warm_tick = 0;
    s.entries.assign(entries.begin(), entries.end());
    const uint32_t skip_ring = ring_buffer_id_cached_.load(std::memory_order_relaxed);
    for (const GpuBindGroupEntry2& e : entries) {
        if (e.resource_id == 0 || e.resource_id == skip_ring) {
            continue;
        }
        if (e.resource_type != static_cast<uint32_t>(GpuBindResourceType::Buffer) &&
            e.resource_type != static_cast<uint32_t>(GpuBindResourceType::TextureView)) {
            continue;
        }
        if (std::find(s.resource_ids.begin(), s.resource_ids.end(), e.resource_id) == s.resource_ids.end()) {
            s.resource_ids.push_back(e.resource_id);
            device_shared_by_resource_[e.resource_id].push_back(header.id);
        }
    }
    device_shared_by_content_[content_hash] = header.id;
    if (out_pinned != nullptr) {
        bind_group_budget_.track_pinned(header.id, gpu::kBindGroupOwnerDevice);
        *out_pinned = true;
    } else {
        bind_group_budget_.track(header.id, gpu::kBindGroupOwnerDevice);
    }
    if (out_shared != nullptr) {
        *out_shared = false;
    }
    return header.id;
}

bool StateBridgeDevice::release_shared_bind_group(uint32_t id, bool allow_warm_park,
                                                  std::vector<uint32_t>* evicted_warm_ids,
                                                  bool count_budget_evict) {
    std::lock_guard lock(shared_bg_mutex_);
    const auto it = device_shared_groups_.find(id);
    if (it == device_shared_groups_.end()) {
        return true;
    }
    if (it->second.refs > 0) {
        --it->second.refs;
    }
    if (it->second.refs != 0) {
        return false;
    }
    if (allow_warm_park && evicted_warm_ids != nullptr && it->second.allow_warm && !it->second.retired &&
        kMaxWarmSharedBindGroups > 0 && !bind_group_budget_.over_limit()) {
        it->second.in_warm = true;
        it->second.warm_tick = ++warm_shared_tick_;
        warm_shared_lru_.emplace_back(it->second.warm_tick, id);
        ++warm_shared_count_;
        while (warm_shared_count_ > kMaxWarmSharedBindGroups && !warm_shared_lru_.empty()) {
            const auto [tick, victim_id] = warm_shared_lru_.front();
            warm_shared_lru_.pop_front();
            const auto vit = device_shared_groups_.find(victim_id);
            if (vit == device_shared_groups_.end() || !vit->second.in_warm || vit->second.warm_tick != tick ||
                vit->second.refs != 0) {
                continue;
            }
            vit->second.in_warm = false;
            --warm_shared_count_;
            evicted_warm_ids->push_back(victim_id);
            erase_device_shared_group_locked(victim_id, /*was_evicted=*/true);
        }
        if (warm_shared_lru_.size() > kMaxWarmSharedBindGroups * 4) {
            compact_warm_shared_lru_locked();
        }
        return false;
    }
    erase_device_shared_group_locked(id, /*was_evicted=*/count_budget_evict);
    return true;
}

void StateBridgeDevice::release_shared_bind_groups_batch(std::span<const uint32_t> ids, bool count_budget_evict,
                                                         std::vector<uint32_t>* last_ref_ids) {
    if (ids.empty()) return;
    std::vector<uint32_t> to_untrack;
    to_untrack.reserve(ids.size());
    {
        std::lock_guard lock(shared_bg_mutex_);
        for (const uint32_t id : ids) {
            const auto it = device_shared_groups_.find(id);
            if (it == device_shared_groups_.end()) {
                to_untrack.push_back(id);
                continue;
            }
            if (it->second.refs > 0) --it->second.refs;
            if (it->second.refs != 0) continue;
            erase_device_shared_group_locked(id, /*was_evicted=*/count_budget_evict, /*defer_untrack=*/true);
            to_untrack.push_back(id);
        }
    }
    if (!to_untrack.empty()) {
        bind_group_budget_.untrack_batch(to_untrack, /*was_evicted=*/count_budget_evict);
        if (last_ref_ids != nullptr) {
            last_ref_ids->insert(last_ref_ids->end(), to_untrack.begin(), to_untrack.end());
        }
    }
}

size_t StateBridgeDevice::evict_warm_shared_bind_groups(size_t max_count, std::vector<uint32_t>* evicted_ids) {
    if (max_count == 0) {
        return 0;
    }
    std::lock_guard lock(shared_bg_mutex_);
    size_t dropped = 0;
    while (dropped < max_count && warm_shared_count_ > 0 && !warm_shared_lru_.empty()) {
        const auto [tick, victim_id] = warm_shared_lru_.front();
        warm_shared_lru_.pop_front();
        const auto vit = device_shared_groups_.find(victim_id);
        if (vit == device_shared_groups_.end() || !vit->second.in_warm || vit->second.warm_tick != tick ||
            vit->second.refs != 0) {
            continue;
        }
        vit->second.in_warm = false;
        --warm_shared_count_;
        if (evicted_ids != nullptr) {
            evicted_ids->push_back(victim_id);
        }
        erase_device_shared_group_locked(victim_id, /*was_evicted=*/true);
        ++dropped;
    }
    if (warm_shared_lru_.size() > kMaxWarmSharedBindGroups * 4) {
        compact_warm_shared_lru_locked();
    }
    return dropped;
}

size_t StateBridgeDevice::enforce_bind_group_budget(CommandEncoder* immediate_encoder, bool force) {
    const size_t lim = bind_group_budget_.limit();
    if (lim == 0 || bind_group_budget_.live() <= lim) {
        return 0;
    }
    const size_t headroom = (lim >= 16u) ? (lim / 4u) : 0u;
    // #2419: every recording thread that saw live > lim used to collect candidates, queue on
    // bridges_mutex_, and then walk every bridge with candidates the first pass had already evicted,
    // holding the lock nearly full time while the frame's recording threads waited on it.
    if (!force) {
        const size_t retry_live = enforce_retry_live_.load(std::memory_order_relaxed);
        if (retry_live != 0 && bind_group_budget_.live() < retry_live) {
            enforce_skipped_backoff_.fetch_add(1u, std::memory_order_relaxed);
            return 0;
        }
    }
    std::unique_lock single(enforce_mutex_, std::try_to_lock);
    if (!single.owns_lock()) {
        enforce_skipped_busy_.fetch_add(1u, std::memory_order_relaxed);
        return 0;
    }
    if (bind_group_budget_.live() <= lim) {
        return 0;  // a pass finished while this caller got here
    }
    enforce_passes_.fetch_add(1u, std::memory_order_relaxed);
    const size_t evicted = enforce_bind_group_budget_pass(lim - headroom, immediate_encoder);
    const size_t live_after = bind_group_budget_.live();
    if (live_after > lim) {
        enforce_no_progress_.fetch_add(1u, std::memory_order_relaxed);
        enforce_retry_live_.store(live_after + std::max<size_t>(headroom, 1u), std::memory_order_relaxed);
    } else {
        enforce_retry_live_.store(0, std::memory_order_relaxed);
    }
    return evicted;
}

size_t StateBridgeDevice::enforce_bind_group_budget_pass(size_t target_live, CommandEncoder* immediate_encoder) {
    const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::BudgetPass);
    size_t total_evicted = 0;

    // Phase 1: in device-shared mode, drain unreferenced warm-pooled bind groups first (no bridge locks).
    if (is_device_shared_mode()) {
        const size_t cur_live = bind_group_budget_.live();
        if (cur_live > target_live) {
            std::vector<uint32_t> warm_victims;
            evict_warm_shared_bind_groups(cur_live - target_live, &warm_victims);
            for (const uint32_t id : warm_victims) {
                defer_destroy_resource(id);
            }
            total_evicted += warm_victims.size();
        }
    }

    // Phase 2: evict oldest unpinned bind groups across all attached command lists.
    if (bind_group_budget_.live() <= target_live) {
        return total_evicted;
    }
    std::vector<gpu::BindGroupEvictCandidate> candidates;
    bind_group_budget_.collect_eviction_candidates(&candidates, target_live);
    if (candidates.empty()) {
        return total_evicted;
    }

    std::vector<uint32_t> shared_ids;
    std::vector<std::pair<uint64_t, uint32_t>> owned_pairs;
    for (const gpu::BindGroupEvictCandidate& c : candidates) {
        if (c.owner_id == gpu::kBindGroupOwnerDevice) {
            shared_ids.push_back(c.id);
        } else {
            owned_pairs.emplace_back(c.owner_id, c.id);
        }
    }
    std::sort(owned_pairs.begin(), owned_pairs.end());
    // #2419: sorted once here; each bridge's list (these plus its owned ids, merged) stays sorted, so no
    // bridge sorts it again (BindGroupCache::evict_gpu_ids, evict_budget_bind_groups_locked).
    std::sort(shared_ids.begin(), shared_ids.end());

    std::vector<uint32_t> to_destroy;
    std::vector<uint32_t> bridge_ids;
    {
        std::lock_guard lock(bridges_mutex_);
        for (CommandListBridge* b : bridges_) {
            bridge_ids.clear();
            if (!shared_ids.empty()) {
                bridge_ids.insert(bridge_ids.end(), shared_ids.begin(), shared_ids.end());
            }
            if (!owned_pairs.empty()) {
                const uint64_t oid = b->budget_owner_id();
                auto it = std::lower_bound(
                    owned_pairs.begin(), owned_pairs.end(), std::pair<uint64_t, uint32_t>{oid, 0u});
                while (it != owned_pairs.end() && it->first == oid) {
                    bridge_ids.push_back(it->second);
                    ++it;
                }
                if (!shared_ids.empty() && bridge_ids.size() > shared_ids.size()) {
                    const auto owned_begin = bridge_ids.begin() + static_cast<std::ptrdiff_t>(shared_ids.size());
                    std::inplace_merge(bridge_ids.begin(), owned_begin, bridge_ids.end());
                }
            }
            if (bridge_ids.empty()) {
                continue;
            }
            if (!b->try_evict_budget_bind_groups(bridge_ids, &to_destroy)) {
                b->queue_budget_eviction(bridge_ids);
            }
        }
    }
    for (const uint32_t id : to_destroy) {
        if (immediate_encoder != nullptr && !is_device_shared_mode()) {
            destroy_or_defer_resource(id, *immediate_encoder);
        } else {
            defer_destroy_resource(id);
        }
    }
    total_evicted += to_destroy.size();
    return total_evicted;
}

void StateBridgeDevice::invalidate_shared_bind_groups_for_resources(std::span<const uint32_t> resource_ids,
                                                                    std::vector<uint32_t>* to_destroy) {
    if (resource_ids.empty()) {
        return;
    }
    std::lock_guard lock(shared_bg_mutex_);
    if (device_shared_groups_.empty()) {
        return;
    }
    std::vector<uint32_t> to_erase;
    for (const uint32_t rid : resource_ids) {
        if (rid == 0) {
            continue;
        }
        const auto rit = device_shared_by_resource_.find(rid);
        if (rit == device_shared_by_resource_.end()) {
            continue;
        }
        for (const uint32_t bg_id : rit->second) {
            const auto sit = device_shared_groups_.find(bg_id);
            if (sit == device_shared_groups_.end()) {
                continue;
            }
            sit->second.retired = true;
            if (const auto c = device_shared_by_content_.find(sit->second.hash);
                c != device_shared_by_content_.end() && c->second == bg_id) {
                device_shared_by_content_.erase(c);
            }
            if (sit->second.refs == 0) {
                if (sit->second.in_warm) {
                    sit->second.in_warm = false;
                    if (warm_shared_count_ > 0) {
                        --warm_shared_count_;
                    }
                }
                to_erase.push_back(bg_id);
            }
        }
        device_shared_by_resource_.erase(rit);
    }
    for (const uint32_t bg_id : to_erase) {
        if (device_shared_groups_.find(bg_id) != device_shared_groups_.end()) {
            if (to_destroy != nullptr) {
                to_destroy->push_back(bg_id);
            }
            erase_device_shared_group_locked(bg_id);
        }
    }
}

void StateBridgeDevice::note_resource_used(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    std::lock_guard lock(retire_mutex_);
    frame_used_resources_.insert(resource_id);
    resource_last_use_[resource_id] = ++resource_use_tick_;
}

void StateBridgeDevice::note_resources_used(std::span<const uint32_t> resource_ids) {
    if (resource_ids.empty()) {
        return;
    }
    std::lock_guard lock(retire_mutex_);
    for (const uint32_t resource_id : resource_ids) {
        if (resource_id != 0) {
            frame_used_resources_.insert(resource_id);
            resource_last_use_[resource_id] = ++resource_use_tick_;
        }
    }
}

void StateBridgeDevice::note_encoder_resource_used(const CommandEncoder& encoder, uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    {
        std::lock_guard lock(bridges_mutex_);
        for (CommandListBridge* b : bridges_) {
            if (&b->encoder() == &encoder) {
                b->add_recorded_resource(resource_id);
                break;
            }
        }
    }
    // Outside bridges_mutex_ (#2419): an LRU eviction scan holds retire_mutex_ (ResourceUseScan) and the
    // texture LRU lock while it asks is_resource_recorded (bridges_mutex_), so taking retire_mutex_ here
    // under bridges_mutex_ deadlocked the scan, this recorder and every thread behind the LRU lock.
    note_resource_used(resource_id);
}

bool StateBridgeDevice::is_resource_used_in_frame(uint32_t resource_id) const {
    if (resource_id == 0) {
        return false;
    }
    std::lock_guard lock(retire_mutex_);
    return frame_used_resources_.count(resource_id) != 0;
}

bool StateBridgeDevice::is_resource_recorded(uint32_t resource_id) const {
    return recorded_counts_.contains(resource_id);
}

uint64_t StateBridgeDevice::resource_last_use_tick(uint32_t resource_id) const {
    if (resource_id == 0) {
        return 0;
    }
    std::lock_guard lock(retire_mutex_);
    const auto it = resource_last_use_.find(resource_id);
    return it != resource_last_use_.end() ? it->second : 0u;
}

bool StateBridgeDevice::destroy_or_defer_resource(uint32_t resource_id, CommandEncoder& encoder) {
    if (resource_id == 0) {
        return false;
    }
    bind_group_trace::note_retire(resource_id);
    {
        std::lock_guard lock(retire_mutex_);
        if (frame_used_resources_.count(resource_id) != 0) {
            if (deferred_destroy_set_.insert(resource_id).second) {
                deferred_destroys_.push_back(resource_id);
            }
            return true;
        }
        resource_last_use_.erase(resource_id);
    }
    bind_group_trace::note_destroy_emitted(resource_id);
    encoder.destroy_resource(resource_id);
    return false;
}

void StateBridgeDevice::defer_destroy_resource(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    bind_group_trace::note_retire(resource_id);
    std::lock_guard lock(retire_mutex_);
    if (deferred_destroy_set_.insert(resource_id).second) {
        deferred_destroys_.push_back(resource_id);
    }
}

void StateBridgeDevice::defer_destroy_unrecorded(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    bind_group_trace::note_retire(resource_id);
    std::lock_guard lock(retire_mutex_);
    unrecorded_destroys_.emplace_back(resource_id, deferred_flushes_.load(std::memory_order_relaxed));
}

bool StateBridgeDevice::take_deferred_destroy(uint32_t resource_id, CommandEncoder& encoder) {
    if (resource_id == 0) {
        return false;
    }
    bool found = false;
    {
        std::lock_guard lock(retire_mutex_);
        if (deferred_destroy_set_.erase(resource_id) != 0) {
            deferred_destroys_.erase(
                std::remove(deferred_destroys_.begin(), deferred_destroys_.end(), resource_id),
                deferred_destroys_.end());
            resource_last_use_.erase(resource_id);
            found = true;
        }
    }
    if (found) {
        bind_group_trace::note_destroy_emitted(resource_id);
        encoder.destroy_resource(resource_id);
    }
    return found;
}

size_t StateBridgeDevice::flush_deferred_destroys_impl(CommandEncoder& encoder, bool respect_unexecuted) {
    std::unordered_set<uint32_t> pinned;
    if (respect_unexecuted) {
        // The distinct ids from the device counts, not every list's set under bridges_mutex_: this
        // runs from advance_present_frame with the texture LRU lock held (#2419).
        recorded_counts_.collect(&pinned);
    }
    std::vector<uint32_t> to_destroy;
    {
        std::lock_guard lock(objects_mutex_);
        ro_pack_pool_.begin_frame(respect_unexecuted && !pinned.empty() ? &pinned : nullptr);
        st_spill_pool_.begin_frame(respect_unexecuted && !pinned.empty() ? &pinned : nullptr);
        if (!retired_ids_.empty()) {
            std::lock_guard rlock(retire_mutex_);
            for (const uint32_t id : retired_ids_) {
                if (id != 0 && deferred_destroy_set_.insert(id).second) {
                    deferred_destroys_.push_back(id);
                }
            }
            retired_ids_.clear();
        }
    }
    {
        std::lock_guard lock(retire_mutex_);
        const uint64_t cur_flush = deferred_flushes_.load(std::memory_order_relaxed);
        // Publish the new epoch before clearing frame_used_resources_ so concurrent recording threads
        // observing frame_flush_epoch() re-note resources into the new frame window.
        deferred_flushes_.store(cur_flush + 1u, std::memory_order_release);
        if (pinned.empty()) {
            to_destroy.swap(deferred_destroys_);
            deferred_destroy_set_.clear();
            frame_used_resources_.clear();
            for (const uint32_t id : to_destroy) {
                resource_last_use_.erase(id);
            }
        } else {
            std::vector<uint32_t> still_deferred;
            still_deferred.reserve(deferred_destroys_.size());
            for (const uint32_t id : deferred_destroys_) {
                if (pinned.count(id) != 0) {
                    still_deferred.push_back(id);
                } else {
                    deferred_destroy_set_.erase(id);
                    resource_last_use_.erase(id);
                    to_destroy.push_back(id);
                }
            }
            deferred_destroys_.swap(still_deferred);
            frame_used_resources_ = std::move(pinned);
        }
        // defer_destroy_unrecorded ids wait for the lists that record them whatever the caller asked
        // (recorded_counts_' shard locks are leaves). An id the ordinary queue holds or destroys now
        // is left to it: one DestroyResource per id.
        if (!unrecorded_destroys_.empty()) {
            std::unordered_set<uint32_t> owned(to_destroy.begin(), to_destroy.end());
            size_t kept = 0;
            for (const auto& [id, queued] : unrecorded_destroys_) {
                if (owned.count(id) != 0 || deferred_destroy_set_.count(id) != 0) {
                    continue;
                }
                const bool young = queued == cur_flush;
                const bool expired = cur_flush - queued >= kUnrecordedDestroyMaxFlushes;
                if (young || (!expired && recorded_counts_.contains(id))) {
                    unrecorded_destroys_[kept++] = {id, queued};
                } else {
                    to_destroy.push_back(id);
                    owned.insert(id);
                }
            }
            unrecorded_destroys_.resize(kept);
        }
    }
    for (const uint32_t id : to_destroy) {
        bind_group_trace::note_destroy_emitted(id);
        encoder.destroy_resource(id);
    }
    return to_destroy.size();
}

size_t StateBridgeDevice::flush_deferred_destroys(CommandEncoder& encoder) {
    return flush_deferred_destroys_impl(encoder, false);
}

void StateBridgeDevice::present(CommandEncoder& encoder) {
    encoder.present();
    flush_deferred_destroys_impl(encoder, false);
}

bool StateBridgeDevice::advance_present_frame(uint64_t present_count, CommandEncoder& encoder) {
    bool advanced = false;
    {
        std::lock_guard lock(retire_mutex_);
        if (present_count > synced_present_count_) {
            synced_present_count_ = present_count;
            ro_reuse_present_.store(present_count, std::memory_order_relaxed);
            advanced = true;
        }
    }
    if (!advanced) {
        return false;
    }
    dyn_index::note_frame();
    {
        std::lock_guard lock(bridges_mutex_);
        for (CommandListBridge* b : bridges_) {
            b->try_unpin_if_executed();
        }
    }
    if (bind_group_budget_.over_limit()) {
        enforce_bind_group_budget(nullptr, /*force=*/true);  // the lists just unpinned: new candidates
    }
    flush_deferred_destroys_impl(encoder, true);
    prune::StateBridgePruner::on_present_frame(*this, present_count);
    return true;
}

size_t StateBridgeDevice::deferred_destroy_count() const {
    std::lock_guard lock(retire_mutex_);
    return deferred_destroys_.size();
}

void StateBridgeDevice::register_shader_module(uint64_t shader_identity, uint32_t module_id) {
    std::unique_lock lock(resources_mutex_);
    shader_modules_[shader_identity] = module_id;
}

bool StateBridgeDevice::set_resident_mip_floor(uint32_t resource_id, uint32_t first_resident_mip) {
    std::unique_lock lock(resources_mutex_);
    const auto it = textures_.find(resource_id);
    if (it == textures_.end()) {
        return false;
    }
    const uint32_t floor = std::min(first_resident_mip, std::max(it->second.mip_levels, 1u) - 1u);
    if (it->second.resident_mip_floor != floor) {
        it->second.resident_mip_floor = floor;
        if (floor != 0) {
            has_mip_offset_or_floor_.store(true, std::memory_order_release);
        }
        residency_epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
    return true;
}

bool StateBridgeDevice::set_host_mip_offset(uint32_t resource_id, uint32_t offset) {
    {
        std::unique_lock lock(resources_mutex_);
        const auto it = textures_.find(resource_id);
        if (it == textures_.end()) {
            return false;
        }
        const uint32_t off = std::min(offset, std::max(it->second.mip_levels, 1u) - 1u);
        if (it->second.host_mip_offset == off) {
            return true;
        }
        it->second.host_mip_offset = off;
        if (off != 0) {
            has_mip_offset_or_floor_.store(true, std::memory_order_release);
        }
        residency_epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
    const std::vector<uint32_t> retired_views = retire_views(resource_id);
    const uint32_t ids[1] = {resource_id};
    notify_bridges_invalidated(ids, retired_views);
    return true;
}

bool StateBridgeDevice::translate_host_mip(uint32_t resource_id, uint32_t* mip) const {
    std::shared_lock lock(resources_mutex_);
    const auto it = textures_.find(resource_id);
    if (it == textures_.end() || it->second.host_mip_offset == 0) {
        return true;
    }
    if (*mip < it->second.host_mip_offset) {
        return false;
    }
    *mip -= it->second.host_mip_offset;
    return true;
}

void shift_view_to_host_mips(uint32_t levels, uint32_t offset, uint16_t* base, uint16_t* count) noexcept {
    levels = std::max(levels, 1u);
    if (offset == 0) {
        return;
    }
    offset = std::min(offset, levels - 1u);
    const uint32_t b = *base;
    const uint32_t end = *count == 0 ? levels : std::min(levels, b + *count);
    const uint32_t nb = std::min(std::max(b, offset), levels - 1u);
    *base = static_cast<uint16_t>(nb - offset);
    if (*count != 0) {
        *count = static_cast<uint16_t>(std::max(end, nb + 1u) - nb);
    }
}

bool clamp_view_to_resident_mips(uint32_t mip_levels, uint32_t resident_floor, float min_lod_clamp, uint16_t* base,
                                 uint16_t* count) noexcept {
    const uint32_t levels = std::max(mip_levels, 1u);
    uint32_t floor = resident_floor;
    if (min_lod_clamp > 0.0f) {  // false for NaN
        floor = std::max(floor, static_cast<uint32_t>(std::floor(std::min(min_lod_clamp, 65535.0f))));
    }
    const uint32_t b = *base;
    if (floor <= b || b >= levels) {
        return false;
    }
    const uint32_t end = *count == 0 ? levels : std::min(levels, b + *count);  // one past the view's last level
    const uint32_t raised = std::min(floor, end - 1u);
    if (raised <= b) {
        return false;
    }
    *base = static_cast<uint16_t>(raised);
    if (*count != 0) {
        *count = static_cast<uint16_t>(end - raised);
    }
    return true;
}

uint32_t held_mip_floor(std::span<const uint64_t> subresource_marks, uint32_t mips, uint32_t layers,
                        bool streamable) noexcept {
    const auto held = [&](uint32_t mip) {
        for (uint32_t slice = 0; slice < layers; ++slice) {
            const size_t index = mip + size_t{slice} * mips;
            if (index < subresource_marks.size() && subresource_marks[index] != 0) {
                return true;
            }
        }
        return false;
    };
    if (!streamable || mips <= 1u || layers == 0u) {
        return 0;
    }
    uint32_t floor = mips;
    while (floor > 0u && held(floor - 1u)) {
        --floor;
    }
    return floor == mips ? 0u : floor;
}

bool StateBridgeDevice::texture_info(uint32_t resource_id, TextureInfo* out) const {
    std::shared_lock lock(resources_mutex_);
    const auto it = textures_.find(resource_id);
    if (it == textures_.end()) {
        return false;
    }
    *out = it->second;
    return true;
}

uint32_t StateBridgeDevice::module_id(uint64_t shader_identity, bool* known) const {
    if (shader_identity == 0) {
        *known = true;
        return 0;
    }
    std::shared_lock lock(resources_mutex_);
    const auto it = shader_modules_.find(shader_identity);
    *known = it != shader_modules_.end();
    return *known ? it->second : 0u;
}

void StateBridgeDevice::register_pipeline_layout(uint64_t first_shader, uint64_t second_shader, PipelineLayoutDesc desc) {
    std::lock_guard lock(objects_mutex_);
    PipelineLayoutRecord* layout = intern_pipeline_layout_locked(desc);
    if (layout != nullptr) {
        layouts_by_shaders_[ShaderPairKey{first_shader, second_shader}] =
            ShaderLayoutEntry{layout, desc.rect_list_expanded};
    }
}

StateBridgeDevice::PipelineLayoutRecord* StateBridgeDevice::intern_pipeline_layout_locked(PipelineLayoutDesc& desc) {
    // Binding arrays (G62) only for a consumer that binds them: otherwise the layout is refused
    // (no layout registered: the pipeline falls back like an unknown one).
    for (const GroupLayoutDesc& g : desc.groups) {
        for (const LayoutBinding& b : g.bindings) {
            if (b.entry.binding_array_size != 0 &&
                (!options_.binding_arrays || b.entry.binding_array_size > kGpuMaxBindingArraySize)) {
                return nullptr;
            }
        }
    }
    std::vector<GroupLayoutRecord*> groups;
    groups.reserve(desc.groups.size() + ((desc.rt_arena || desc.ro_pack || desc.st_spill || desc.dyn_heap) ? 4u : 0u));
    std::vector<uint8_t> group_modified;
    dynamic_cbv::promote_layout_dynamic_buffers(desc.groups, options_.dynamic_uniform_offsets,
                                                options_.dynamic_storage_offsets, &group_modified);
    for (size_t gi = 0; gi < desc.groups.size(); ++gi) {
        GroupLayoutDesc& g = desc.groups[gi];
        auto record = std::make_unique<GroupLayoutRecord>();
        record->layout_entries.reserve(g.bindings.size());
        record->entries.reserve(g.bindings.size());
        record->joins.reserve(g.bindings.size());
        for (LayoutBinding b : g.bindings) {
            b.join.binding = b.entry.binding;
            record->layout_entries.push_back(b.entry);
            if (b.entry.binding_array_size == 0) {
                b.join.array_size = 0;
                b.join.array_index = 0;
                record->entries.push_back(b.entry);
                record->joins.push_back(b.join);
                continue;
            }
            // Binding array: one bind group entry (and join) per element.
            record->header.flags |= GpuLayoutFlags::BindingArrays;
            b.join.array_size = b.entry.binding_array_size;
            for (uint32_t k = 0; k < b.entry.binding_array_size; ++k) {
                b.join.array_index = k;
                record->entries.push_back(b.entry);
                record->joins.push_back(b.join);
            }
        }
        // A layout that differs from the manifest's no longer carries the manifest id.
        record->header.content_id = group_modified[gi] != 0 ? 0 : g.content_id;
        record->from_manifest = g.content_id != 0;
        record->header.entry_count = static_cast<uint32_t>(record->layout_entries.size());
        record->sbuf_stride_tables = g.sbuf_stride_tables;

        uint64_t ghash = hash_combine64(splitmix64(record->header.content_id), record->header.flags);
        ghash = hash_combine64(ghash, record->layout_entries.size());
        if (!record->layout_entries.empty()) {
            ghash = hash_combine64(
                ghash, fnv1a_hash64(record->layout_entries.data(),
                                    record->layout_entries.size() * sizeof(GpuBindGroupLayoutEntry)));
        }
        for (const d3d::ShaderBinding& j : record->joins) { ghash = hash_shader_binding(ghash, j); }
        if (!record->sbuf_stride_tables.empty()) ghash = sbuf_stride::hash_tables(ghash, record->sbuf_stride_tables);
        record->content_hash = ghash;

        GroupLayoutRecord* found = nullptr;
        if (const auto bit = group_layouts_by_hash_.find(ghash); bit != group_layouts_by_hash_.end()) {
            for (GroupLayoutRecord* existing : bit->second) {
                if (!existing->runtime_owned && existing->header.content_id == record->header.content_id &&
                    existing->header.flags == record->header.flags &&
                    existing->entries.size() == record->entries.size() &&
                    existing->layout_entries.size() == record->layout_entries.size() &&
                    // memcmp with null pointers is undefined even for size 0 (both vectors empty).
                    (record->layout_entries.empty() ||
                     std::memcmp(existing->layout_entries.data(), record->layout_entries.data(),
                                 record->layout_entries.size() * sizeof(GpuBindGroupLayoutEntry)) == 0)) {
                    const bool same_joins = std::equal(
                        existing->joins.begin(), existing->joins.end(), record->joins.begin(),
                        [](const d3d::ShaderBinding& a, const d3d::ShaderBinding& b) { return d3d::same_join(a, b); });
                    if (same_joins && existing->sbuf_stride_tables == record->sbuf_stride_tables) {
                        found = existing;
                        break;
                    }
                }
            }
        }
        if (found == nullptr) {
            record->id = allocate_id();
            record->header.id = record->id;
            record->hot_meta = bind_group_hot_meta::LayoutHotMeta::build(record->entries, record->joins);
            found = record.get();
            group_layouts_by_hash_[ghash].push_back(found);
            group_layouts_.push_back(std::move(record));
        } else if (g.content_id != 0) {
            found->from_manifest = true;
        }
        if (empty_group_layout_ == nullptr && found->header.content_id == 0 && found->header.flags == 0 &&
            found->layout_entries.empty()) {
            empty_group_layout_ = found;
        }
        groups.push_back(found);
    }

    const uint32_t ro_pack_vis =
        desc.ro_pack ? (desc.ro_pack_visibility != 0
                            ? desc.ro_pack_visibility
                            : ((desc.rt_arena || desc.st_spill)
                                   ? GpuShaderStageBits::Compute
                                   : (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment |
                                      GpuShaderStageBits::Compute)))
                     : 0u;
    const uint32_t st_spill_vis =
        desc.st_spill ? (desc.st_spill_visibility != 0 ? desc.st_spill_visibility : GpuShaderStageBits::Compute) : 0u;
    if (desc.rt_arena || desc.ro_pack || desc.st_spill || desc.dyn_heap) {
        static_assert(rt_arena::kBindGroup == ro_pack::kBindGroup, "rt_arena and ro_pack must share group 3");
        static_assert(dyn_heap::kBindGroup == ro_pack::kBindGroup, "dyn_heap and ro_pack must share group 3");
        static_assert(st_spill::kBindGroup == ro_pack::kBindGroup, "st_spill and ro_pack must share group 3");
        if (groups.size() > ro_pack::kBindGroup) {
            return nullptr;  // the runtime owns group 3
        }
        while (groups.size() < ro_pack::kBindGroup) {
            if (empty_group_layout_ == nullptr) {
                auto record = std::make_unique<GroupLayoutRecord>();
                record->id = allocate_id();
                record->header.id = record->id;
                record->runtime_owned = false;
                record->content_hash = hash_combine64(splitmix64(0), 0);
                record->content_hash = hash_combine64(record->content_hash, 0);
                empty_group_layout_ = record.get();
                group_layouts_by_hash_[record->content_hash].push_back(empty_group_layout_);
                group_layouts_.push_back(std::move(record));
            }
            groups.push_back(empty_group_layout_);
        }
        const uint8_t dyn_extra = desc.dyn_heap ? std::max<uint8_t>(desc.dyn_heap_extra_arenas, desc.dyn_heap_arena1 ? 1u : 0u) : 0u;
        const RuntimeGroup3Key g3_key{desc.rt_arena, desc.ro_pack, desc.st_spill, ro_pack_vis, st_spill_vis, desc.dyn_heap, dyn_extra, 0u, desc.ro_pack ? desc.ro_pack_direct : 0u};
        GroupLayoutRecord*& g3 = runtime_group3_layouts_[g3_key];
        if (g3 == nullptr) {
            auto record = std::make_unique<GroupLayoutRecord>();
            record->id = allocate_id();
            record->header.id = record->id;
            if (desc.ro_pack) {
                GpuBindGroupLayoutEntry entry{};
                entry.binding = ro_pack::kBindBuffer;
                entry.visibility = ro_pack_vis;
                entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
                record->entries.push_back(entry);
                record->layout_entries.push_back(entry);
                record->joins.push_back(d3d::ShaderBinding{});
            }
            for (uint32_t j = 0; j < g3_key.ro_pack_direct; ++j) {
                const GpuBindGroupLayoutEntry entry = ro_pack_direct::layout_entry(j, ro_pack_vis);
                record->entries.push_back(entry);
                record->layout_entries.push_back(entry);
                record->joins.push_back(d3d::ShaderBinding{});
            }
            if (desc.st_spill) {
                GpuBindGroupLayoutEntry entry{};
                entry.binding = st_spill::kBindBuffer;
                entry.visibility = st_spill_vis;
                entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
                record->entries.push_back(entry);
                record->layout_entries.push_back(entry);
                record->joins.push_back(d3d::ShaderBinding{});
            }
            if (desc.dyn_heap) {
                const uint32_t dyn_end = dyn_heap::kBindCtx + g3_key.dyn_heap_extra_arenas;
                for (uint32_t b = dyn_heap::kBindMeta; b <= dyn_end; ++b) {
                    GpuBindGroupLayoutEntry entry{};
                    entry.binding = b;
                    entry.visibility = GpuShaderStageBits::Compute;
                    entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                    entry.binding_type = static_cast<uint8_t>(b == dyn_heap::kBindCtx ? GpuBufferBindingType::Uniform
                                                                                       : GpuBufferBindingType::ReadOnlyStorage);
                    record->entries.push_back(entry);
                    record->layout_entries.push_back(entry);
                    record->joins.push_back(d3d::ShaderBinding{});
                }
            }
            if (desc.rt_arena) {
                for (uint32_t b = rt_arena::kBindArena0; b <= rt_arena::kBindStats; ++b) {
                    GpuBindGroupLayoutEntry entry{};
                    entry.binding = b;
                    entry.visibility = GpuShaderStageBits::Compute;
                    entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                    entry.binding_type = static_cast<uint8_t>(b == rt_arena::kBindDirectory
                                                                  ? GpuBufferBindingType::ReadOnlyStorage
                                                                  : GpuBufferBindingType::Storage);
                    record->entries.push_back(entry);
                    record->layout_entries.push_back(entry);
                    record->joins.push_back(d3d::ShaderBinding{});
                }
            }
            record->header.entry_count = static_cast<uint32_t>(record->layout_entries.size());
            record->hot_meta = bind_group_hot_meta::LayoutHotMeta::build(record->entries, record->joins);
            record->runtime_owned = true;
            g3 = record.get();
            if (desc.rt_arena && !desc.ro_pack && !desc.st_spill && !desc.dyn_heap) {
                rt_group_layout_ = g3;
            }
            group_layouts_.push_back(std::move(record));
        }
        groups.push_back(g3);
    }

    uint64_t pl_hash = hash_combine64(
        splitmix64(desc.content_id),
        (desc.rt_arena ? 1ull : 0ull) | (desc.ro_pack ? 2ull : 0ull) | (desc.st_spill ? 4ull : 0ull) |
            (uint64_t{ro_pack_vis} << 8) | (uint64_t{st_spill_vis} << 24) | (uint64_t{desc.ro_pack_direct} << 40));
    for (const GroupLayoutRecord* grp : groups) {
        pl_hash = hash_combine64(pl_hash, grp != nullptr ? grp->id : 0u);
    }
    if (desc.dyn_heap) {
        pl_hash = hash_combine64(pl_hash, 0x64796e68ull + std::max<uint8_t>(desc.dyn_heap_extra_arenas, desc.dyn_heap_arena1 ? 1u : 0u));
    }
    if (desc.ro_pack) {
        pl_hash = hash_combine64(pl_hash, desc.ro_pack_entries.size());
        for (const LayoutBinding& rb : desc.ro_pack_entries) {
            pl_hash = hash_combine64(pl_hash, fnv1a_hash64(&rb.entry, sizeof(rb.entry)));
            pl_hash = hash_shader_binding(pl_hash, rb.join);
        }
    }
    if (desc.st_spill) {
        pl_hash = hash_combine64(pl_hash, desc.st_spill_entries.size());
        for (const LayoutBinding& sb : desc.st_spill_entries) {
            pl_hash = hash_combine64(pl_hash, fnv1a_hash64(&sb.entry, sizeof(sb.entry)));
            pl_hash = hash_shader_binding(pl_hash, sb.join);
        }
    }

    PipelineLayoutRecord* layout = nullptr;
    if (const auto pit = pipeline_layouts_by_hash_.find(pl_hash); pit != pipeline_layouts_by_hash_.end()) {
        for (PipelineLayoutRecord* existing : pit->second) {
            if (existing->groups == groups && existing->content_id == desc.content_id &&
                existing->rt_arena == desc.rt_arena && existing->ro_pack == desc.ro_pack &&
                existing->dyn_heap == desc.dyn_heap && existing->dyn_heap_extra_arenas == std::max<uint8_t>(desc.dyn_heap_extra_arenas, desc.dyn_heap_arena1 ? 1u : 0u) &&
                existing->ro_pack_visibility == ro_pack_vis && existing->ro_pack_direct == desc.ro_pack_direct &&
                existing->ro_pack_entries.size() == desc.ro_pack_entries.size() &&
                existing->st_spill == desc.st_spill && existing->st_spill_visibility == st_spill_vis &&
                existing->st_spill_entries.size() == desc.st_spill_entries.size()) {
                bool same_entries = true;
                for (size_t i = 0; i < desc.ro_pack_entries.size(); ++i) {
                    if (std::memcmp(&existing->ro_pack_entries[i].entry, &desc.ro_pack_entries[i].entry,
                                    sizeof(GpuBindGroupLayoutEntry)) != 0 ||
                        !d3d::same_join(existing->ro_pack_entries[i].join, desc.ro_pack_entries[i].join)) {
                        same_entries = false;
                        break;
                    }
                }
                for (size_t i = 0; same_entries && i < desc.st_spill_entries.size(); ++i) {
                    if (std::memcmp(&existing->st_spill_entries[i].entry, &desc.st_spill_entries[i].entry,
                                    sizeof(GpuBindGroupLayoutEntry)) != 0 ||
                        !d3d::same_join(existing->st_spill_entries[i].join, desc.st_spill_entries[i].join)) {
                        same_entries = false;
                        break;
                    }
                }
                if (same_entries) {
                    layout = existing;
                    break;
                }
            }
        }
    }
    if (layout == nullptr) {
        auto record = std::make_unique<PipelineLayoutRecord>();
        record->id = allocate_id();
        record->content_id = desc.content_id;
        record->content_hash = pl_hash;
        record->groups = std::move(groups);
        record->rt_arena = desc.rt_arena;
        record->rt_address_sources = desc.rt_address_sources;
        record->ro_pack = desc.ro_pack;
        record->ro_pack_visibility = ro_pack_vis;
        record->ro_pack_direct = desc.ro_pack_direct;
        record->ro_pack_entries = desc.ro_pack_entries;
        record->dyn_heap = desc.dyn_heap; record->dyn_heap_arena1 = desc.dyn_heap_arena1; record->dyn_heap_extra_arenas = std::max<uint8_t>(desc.dyn_heap_extra_arenas, desc.dyn_heap_arena1 ? 1u : 0u);
        record->st_spill = desc.st_spill;
        record->st_spill_visibility = st_spill_vis;
        record->st_spill_entries = desc.st_spill_entries;
        layout = record.get();
        pipeline_layouts_by_hash_[pl_hash].push_back(layout);
        pipeline_layouts_.push_back(std::move(record));
    }
    return layout;
}

StateBridgeDevice::PipelineLayoutRecord* StateBridgeDevice::find_layout(uint64_t first_shader,
                                                                        uint64_t second_shader,
                                                                        bool* out_rect_list_expanded) {
    std::lock_guard lock(objects_mutex_);
    const auto it = layouts_by_shaders_.find(ShaderPairKey{first_shader, second_shader});
    if (it == layouts_by_shaders_.end()) {
        if (out_rect_list_expanded != nullptr) {
            *out_rect_list_expanded = false;
        }
        return nullptr;
    }
    if (out_rect_list_expanded != nullptr) {
        *out_rect_list_expanded = it->second.rect_list_expanded;
    }
    return it->second.layout;
}

void StateBridgeDevice::ensure_layout_emitted(PipelineLayoutRecord* layout, CommandEncoder& encoder) {
    if (layout == nullptr) {
        return;
    }
    prewarm_barrier();  // a layout the prewarm is emitting right now is complete (and submitted) once this returns
    ensure_layout_emitted_impl(layout, encoder, false);
}

void StateBridgeDevice::ensure_layout_emitted_impl(PipelineLayoutRecord* layout, CommandEncoder& encoder,
                                                   bool by_prewarm) {
    if (layout->emitted.load(std::memory_order_acquire)) [[likely]] {
        return;
    }
    std::lock_guard lock(objects_mutex_);
    if (layout->emitted.load(std::memory_order_relaxed)) {
        return;
    }
    std::array<uint32_t, 8> stack_ids{};
    std::vector<uint32_t> heap_ids;
    uint32_t* group_ids = stack_ids.data();
    const size_t n = layout->groups.size();
    if (n > stack_ids.size()) {
        heap_ids.resize(n);
        group_ids = heap_ids.data();
    }
    for (size_t i = 0; i < n; ++i) {
        GroupLayoutRecord* group = layout->groups[i];
        if (!group->emitted) {
            auto emit_group = [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &group->header, sizeof(group->header),
                                group->layout_entries.data(),
                                static_cast<uint32_t>(group->layout_entries.size() * sizeof(GpuBindGroupLayoutEntry)));
            };
            // Always route through emit_device_object (even for prewarm) so Device::emit_locked
            // atomically materializes BGL/PL before whichever consumer (CreateBindGroup2 or
            // CreateRenderPipeline2/CreateComputePipeline2) reaches submit_mutex_ first.
            emit_device_object(group->id, encoder, emit_group);
            group->emitted = true;
            group->emitted_by_prewarm = by_prewarm;
        }
        group_ids[i] = group->id;
    }
    GpuCreatePipelineLayoutPayload header{};
    header.id = layout->id;
    header.bind_group_layout_count = static_cast<uint32_t>(n);
    header.content_id = layout->content_id;
    auto emit_pl = [&](CommandEncoder& dst) {
        dst.emit_packet(GpuOpcode::CreatePipelineLayout, &header, sizeof(header), group_ids,
                        static_cast<uint32_t>(n * sizeof(uint32_t)));
    };
    emit_device_object(layout->id, encoder, emit_pl);
    if (bind_group_create_log::enabled()) [[unlikely]] {
        // What dynamic-offset CBV groups would take of this layout: its uniform buffers plus root constants.
        uint32_t cbvs = 0, root_constants = 0;
        for (const GroupLayoutRecord* g : layout->groups) {
            for (size_t k = 0; k < g->entries.size(); ++k) {
                if (g->entries[k].type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                    g->entries[k].binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform)) {
                    (k < g->joins.size() && g->joins[k].root_constants ? root_constants : cbvs) += 1;
                }
            }
        }
        bind_group_create_log::note_layout(cbvs, root_constants);
    }
    layout->emitted_by_prewarm = by_prewarm;
    layout->emitted.store(true, std::memory_order_release);
}

StateBridgeDevice::SamplerKey StateBridgeDevice::make_sampler_key(const GpuCreateSampler2Payload& payload) noexcept {
    SamplerKey key{};
    key.address_u = payload.address_u;
    key.address_v = payload.address_v;
    key.address_w = payload.address_w;
    key.mag_filter = payload.mag_filter;
    key.min_filter = payload.min_filter;
    key.mipmap_filter = payload.mipmap_filter;
    key.compare = payload.compare;
    key.max_anisotropy = payload.max_anisotropy;
    key.lod_min_clamp_bits = canonical_finite_bits(payload.lod_min_clamp);
    key.lod_max_clamp_bits = canonical_finite_bits(payload.lod_max_clamp);
    return key;
}

uint32_t StateBridgeDevice::intern_sampler(const d3d::SamplerDesc& desc, CommandEncoder& encoder, uint64_t* diagnostics) {
    bool exact = true;
    GpuCreateSampler2Payload payload = to_sampler_payload(desc, &exact);
    if (!exact && diagnostics != nullptr) {
        *diagnostics |= BridgeDiag::SamplerApproximated;
    }
    const SamplerKey key = make_sampler_key(payload);
    std::lock_guard lock(objects_mutex_);
    if (const auto it = samplers_.find(key); it != samplers_.end()) {
        return it->second;
    }
    payload.id = allocate_id();
    emit_device_object(payload.id, encoder, [&](CommandEncoder& dst) {
        dst.emit_packet(GpuOpcode::CreateSampler2, &payload, sizeof(payload));
    });
    samplers_.emplace(key, payload.id);
    adjust_gauge(g_live_samplers, samplers_tracked_, samplers_.size());
    return payload.id;
}

uint32_t StateBridgeDevice::ensure_root_constant_ring(CommandEncoder& encoder) {
    if (const uint32_t cached = ring_buffer_id_cached_.load(std::memory_order_acquire); cached != 0) {
        return cached;
    }
    std::lock_guard lock(objects_mutex_);
    if (ring_buffer_id_ == 0) {
        ring_buffer_id_ = allocate_id();
        emit_device_object(ring_buffer_id_, encoder, [&](CommandEncoder& dst) {
            // Storage: the ExecuteIndirect root-constant pass writes per-command slots (indirect_constants_wgsl).
            dst.create_buffer(ring_buffer_id_,
                              GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst | GpuBufferUsage::Storage,
                              options_.root_constant_ring_bytes);
        });
        ring_buffer_id_cached_.store(ring_buffer_id_, std::memory_order_release);
    }
    return ring_buffer_id_;
}

uint32_t StateBridgeDevice::rt_prepare_dispatch(const GroupLayoutRecord& group,
                                                const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                                                CommandEncoder& encoder,
                                                const std::vector<rt_residency::AddressSource>* sources,
                                                const rt_residency::DispatchInputs* inputs,
                                                const ro_pack::Slice* ro_pack_slice,
                                                const st_spill::Slice* st_spill_slice, bool include_mesh_output,
                                                const dyn_heap::Bindings* dyn,
                                                const ro_pack_direct::Bindings* ro_direct) {
    uint32_t result_id = 0;
    std::vector<uint32_t> evicted;
    {
    std::lock_guard lock(objects_mutex_);
    if (rt_arena_ == nullptr) {
        // Bookkeeping only (no GPU buffers yet): the counters work with RT off.
        rt_arena_ = std::make_unique<rt_arena::Arena>(options_.rt_arenas, options_.rt_pages_per_arena);
        rt_arena::set_report_provider(this, [this] { return rt_report_json(); });
    }
    rt_arena::Arena& arena = *rt_arena_;
    if (!options_.rt_enabled) {
        arena.note_skip(rt_arena::SkipReason::RtOff);
        return 0;
    }
    arena.begin_dispatch();
    // 1. Faults logged for earlier dispatches become resident even without static address_sources.
    if (rt_fault_issued_ != rt_fault_consumed_ && rt_fault_done_.load(std::memory_order_acquire) >= rt_fault_issued_) {
        rt_fault_consumed_ = rt_fault_issued_;
        if (rt_faults_.consume(rt_fault_words_.get(), rt_residency::kStatsWords, arena)) {
            rt_fault_zero_pending_ = true;  // words 1..31 are zeroed on the GPU before this dispatch
        }
    }
    if (sources != nullptr && !sources->empty() && inputs != nullptr) {
        // 2. Plan from the stage's address sources and ensure (a counted skip leaves nothing recorded).
        rt_residency::Plan plan;
        const rt_residency::Outcome out = rt_residency::prepare_dispatch(arena, *sources, *inputs, &plan);
        ++rt_plans_;
        rt_unresolved_ += plan.unresolved;
        for (size_t i = 0; i < static_cast<size_t>(rt_residency::Unresolved::Count); ++i) {
            rt_unresolved_by_reason_[i] += plan.unresolved_by_reason[i];
        }
        rt_tables_followed_ += plan.tables_followed;
        rt_table_buffers_ += plan.table_buffers;
        for (size_t i = 0; i < static_cast<size_t>(rt_residency::TableSkip::Count); ++i) {
            rt_table_skips_[i] += plan.table_skips[i];
        }
        rt_structures_ += plan.structures;
        rt_bad_headers_ += plan.bad_headers;
        if (!out.ok) {
            return 0;
        }
    }
    for (const auto& [addr, size] : ranges) {
        const rt_arena::Ensure e = arena.ensure_range(addr, size);
        if (e == rt_arena::Ensure::ArenaFull || e == rt_arena::Ensure::TableFull) {
            arena.note_skip(rt_arena::SkipReason::ArenaFull);
            return 0;
        }
        if (e == rt_arena::Ensure::OutOfRange) {
            arena.note_skip(rt_arena::SkipReason::NotResident);
            return 0;
        }
    }
    if (rt_dir_buffer_ == 0) {
        const uint32_t dir_id = (rt_dir_buffer_ = allocate_id());
        const uint64_t dir_bytes = (static_cast<uint64_t>(rt_arena::kTopEntries) +
                                    static_cast<uint64_t>(rt_arena::kMaxL2Tables) * rt_arena::kL2Entries) * 4u;
        emit_device_object(dir_id, encoder, [dir_id, dir_bytes](CommandEncoder& dst) { dst.create_buffer(dir_id, GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, dir_bytes); });
        const uint32_t stats_id = (rt_stats_buffer_ = allocate_id());
        emit_device_object(stats_id, encoder, [stats_id](CommandEncoder& dst) { dst.create_buffer(stats_id, GpuBufferUsage::Storage | GpuBufferUsage::CopyDst | GpuBufferUsage::CopySrc, 256); });
    }
    if (rt_fault_words_ == nullptr) { rt_fault_words_ = std::make_unique<uint32_t[]>(rt_residency::kStatsWords); }
    if (rt_fault_zero_pending_) {
        static const uint32_t zeros[rt_residency::kStatsWords - 1] = {};
        encoder.write_buffer(rt_stats_buffer_, 4u, zeros, sizeof(zeros));
        rt_fault_zero_pending_ = false;
    }
    // Demand-allocate each RT arena on first actual page upload (untouched arenas stay 0 / dummy -> saves ~1.5 GiB).
    const std::vector<rt_arena::Upload> uploads = arena.take_uploads();
    if (!uploads.empty()) {
        const uint64_t arena_bytes = static_cast<uint64_t>(options_.rt_pages_per_arena) * rt_arena::kPageBytes;
        const uint32_t arenas = std::min(std::max(options_.rt_arenas, 1u), rt_arena::kArenaCount);
        bool any_arena_created = false;
        for (const rt_arena::Upload& u : uploads) {
            if (u.arena < arenas && rt_buffers_[u.arena] == 0) {
                const uint32_t id = (rt_buffers_[u.arena] = allocate_id());
                emit_device_object(id, encoder, [id, arena_bytes](CommandEncoder& dst) { dst.create_buffer(id, GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, arena_bytes); });
                any_arena_created = true;
            }
        }
        if (any_arena_created) {
            for (const auto& [lid, bg] : rt_groups_) { if (bg != 0) evicted.push_back(bg); }
            rt_groups_.clear();
            runtime_group3_cache_.erase_if([](const RuntimeGroup3BindGroupKey& k) { return k.rt_arena; }, &evicted);
        }
    }
    static thread_local std::vector<uint8_t> page;
    page.resize(rt_arena::kPageBytes);
    for (const rt_arena::Upload& u : uploads) {
        if (u.zero_fill) { std::memset(page.data(), 0, page.size()); }
        else if (!rt_residency::read_arena_page_best_effort(options_.rt_page_reader, u.page << rt_arena::kPageShift, page.data(), page.size())) { arena.note_unreadable(); }
        encoder.write_buffer(rt_buffers_[u.arena], static_cast<uint32_t>(rt_arena::slot_byte_offset(u.slot)), page.data(), static_cast<uint32_t>(page.size()));
    }
    uint32_t first = 0, last = 0;
    if (arena.take_dir_dirty(&first, &last)) {
        encoder.write_buffer(rt_dir_buffer_, first * 4u, arena.directory().data() + first, (last - first + 1u) * 4u);
    }
    const bool has_ro = ro_pack_slice != nullptr && ro_pack_slice->valid();
    const bool has_st = st_spill_slice != nullptr && st_spill_slice->valid();
    const bool has_dyn = dyn != nullptr && dyn->valid();
    if (include_mesh_output && mesh_output_buffer_ == 0) {
        mesh_output_buffer_ = allocate_id();
        emit_device_object(mesh_output_buffer_, encoder, [&](CommandEncoder& dst) {
            dst.create_buffer(mesh_output_buffer_, GpuBufferUsage::Storage, kMeshOutputBytes);
        });
        mesh_output_buffer_cached_.store(mesh_output_buffer_, std::memory_order_release);
    }
    if (has_ro || has_st || has_dyn || include_mesh_output) {
        const RuntimeGroup3BindGroupKey key{
            group.id, has_ro ? ro_pack_slice->buffer_id : 0u, has_ro ? ro_pack_slice->byte_offset : 0ull,
            has_ro ? ro_pack_slice->byte_size : 0ull, has_st ? st_spill_slice->buffer_id : 0u,
            has_st ? st_spill_slice->byte_offset : 0ull, has_st ? st_spill_slice->byte_size : 0ull, true,
            has_dyn ? dyn->meta : 0u, has_dyn ? dyn->arena : 0u, has_dyn ? dyn->ctx : 0u, has_dyn ? dyn->arena1 : 0u, has_dyn ? dyn->arena2 : 0u, has_dyn ? dyn->arena3 : 0u, include_mesh_output, has_ro && ro_direct != nullptr ? *ro_direct : ro_pack_direct::Bindings{},
        };
        if (const auto hit = runtime_group3_cache_.find_and_touch(key); hit.id != 0u) {
            result_id = hit.id;
        } else {
            const uint32_t candidate_id = allocate_id();
            const uint32_t rt_bufs[6] = {rt_buffers_[0], rt_buffers_[1], rt_buffers_[2],
                                         rt_buffers_[3], rt_dir_buffer_, rt_stats_buffer_};
            GpuBindGroupEntry2 e[16 + ro_pack_direct::kMaxDirect]{};
            const uint32_t count = fill_runtime_group3_entries(key, mesh_output_buffer_, rt_bufs, has_dyn ? dyn->meta_bytes : 0u, has_dyn ? dyn->arena_bytes : 0u, has_dyn ? dyn->arena1_bytes : 0u, e, has_dyn ? dyn->arena2_bytes : 0u, has_dyn ? dyn->arena3_bytes : 0u);
            GpuCreateBindGroup2Payload g{candidate_id, group.id, count, 0u};
            emit_device_object(candidate_id, encoder, [g, e, count](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e,
                                static_cast<uint32_t>(count * sizeof(GpuBindGroupEntry2)));
            });
            const auto pub = runtime_group3_cache_.publish_or_get(key, candidate_id, &evicted);
            if (!pub.inserted) {
                evicted.push_back(candidate_id);
            }
            result_id = pub.id;
        }
    } else {
        uint32_t& id = rt_groups_[group.id];
        if (id == 0) {
            id = allocate_id();
            GpuBindGroupEntry2 e[6]{};
            for (uint32_t i = 0; i < 6; ++i) {
                e[i].binding = rt_arena::kBindArena0 + i;
                e[i].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
                e[i].resource_id = i < rt_arena::kArenaCount ? rt_buffers_[i]
                                   : i == 4                   ? rt_dir_buffer_
                                                              : rt_stats_buffer_;
            }
            GpuCreateBindGroup2Payload g{};
            g.id = id;
            g.layout_id = group.id;
            g.entry_count = 6;
            emit_device_object(id, encoder, [g, e](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        }
        result_id = id;
    }
    arena.note_dispatch();
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_resource(old_id);
    }
    return result_id;
}

void StateBridgeDevice::rt_mark_cpu_dirty(uint64_t addr, uint64_t size) {
    std::lock_guard lock(objects_mutex_);
    if (rt_arena_ == nullptr || size == 0) {
        return;
    }
    for (uint64_t p = rt_arena::page_of(addr); p <= rt_arena::page_of(addr + size - 1); ++p) {
        rt_arena_->mark_cpu_dirty(p);
    }
}

void StateBridgeDevice::rt_mark_cpu_remapped(uint64_t addr, uint64_t size) {
    std::lock_guard lock(objects_mutex_);
    if (rt_arena_ != nullptr) {
        rt_arena_->mark_cpu_remapped(addr, size);
    }
}

bool StateBridgeDevice::rt_fault_readback_begin(GpuReadbackBufferPayload* payload, uint32_t* stats_buffer_id) {
    std::lock_guard lock(objects_mutex_);
    if (!options_.rt_enabled || rt_stats_buffer_ == 0 || rt_fault_words_ == nullptr) {
        return false;
    }
    if (rt_fault_issued_ != rt_fault_consumed_) {
        return false;  // one in flight or landed but not consumed yet (the next prepare does): never queue
    }
    ++rt_fault_issued_;
    payload->seq = rt_fault_issued_;
    payload->buffer_id = rt_stats_buffer_;
    payload->src_offset = 0;
    payload->size = rt_residency::kStatsWords * 4u;
    payload->dst_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rt_fault_words_.get()));
    payload->done_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&rt_fault_done_));
    *stats_buffer_id = rt_stats_buffer_;
    return true;
}

bool StateBridgeDevice::rt_read_guest(uint64_t addr, void* dst, size_t bytes) const {
    return options_.rt_page_reader && options_.rt_page_reader(addr, dst, bytes);
}

std::string StateBridgeDevice::rt_report_json() {
    std::lock_guard lock(objects_mutex_);
    if (rt_arena_ == nullptr) {
        return "{}";
    }
    std::string out = rt_arena_->json();
    if (!out.empty() && out.back() == '}') {
        uint32_t arenas_alloc = 0;
        for (uint32_t b : rt_buffers_) arenas_alloc += b != 0 ? 1u : 0u;
        char buf[1024];
        std::snprintf(buf, sizeof buf,
                      ", \"arenas_allocated\": %u, \"residency\": {\"plans\": %llu, \"unresolved_sources\": %llu, "
                      "\"unresolved_by_reason\": {\"%s\": %llu, \"%s\": %llu, \"%s\": %llu, \"%s\": %llu, \"%s\": %llu}, "
                      "\"structures\": %llu, "
                      "\"tables_followed\": %llu, \"table_buffers\": %llu, "
                      "\"table_skips\": {\"%s\": %llu, \"%s\": %llu, \"%s\": %llu, \"%s\": %llu, \"%s\": %llu}, "
                      "\"bad_headers\": %llu, \"fault_readbacks_issued\": %u, \"fault\": ",
                      arenas_alloc, (unsigned long long)rt_plans_, (unsigned long long)rt_unresolved_,
                      rt_residency::unresolved_name(rt_residency::Unresolved::NoInput),
                      (unsigned long long)rt_unresolved_by_reason_[0],
                      rt_residency::unresolved_name(rt_residency::Unresolved::Unbound),
                      (unsigned long long)rt_unresolved_by_reason_[1],
                      rt_residency::unresolved_name(rt_residency::Unresolved::Null),
                      (unsigned long long)rt_unresolved_by_reason_[2],
                      rt_residency::unresolved_name(rt_residency::Unresolved::DescriptorTable),
                      (unsigned long long)rt_unresolved_by_reason_[3],
                      rt_residency::unresolved_name(rt_residency::Unresolved::OutOfRange),
                      (unsigned long long)rt_unresolved_by_reason_[4],
                      (unsigned long long)rt_structures_, (unsigned long long)rt_tables_followed_,
                      (unsigned long long)rt_table_buffers_,
                      rt_residency::table_skip_name(rt_residency::TableSkip::Zero), (unsigned long long)rt_table_skips_[0],
                      rt_residency::table_skip_name(rt_residency::TableSkip::NotBuffer),
                      (unsigned long long)rt_table_skips_[1],
                      rt_residency::table_skip_name(rt_residency::TableSkip::Unreadable),
                      (unsigned long long)rt_table_skips_[2],
                      rt_residency::table_skip_name(rt_residency::TableSkip::NullBase),
                      (unsigned long long)rt_table_skips_[3],
                      rt_residency::table_skip_name(rt_residency::TableSkip::Truncated),
                      (unsigned long long)rt_table_skips_[4],
                      (unsigned long long)rt_bad_headers_, rt_fault_issued_);
        out.pop_back();
        out += buf;
        out += rt_faults_.json();
        out += "}}";
    }
    return out;
}

uint32_t StateBridgeDevice::ensure_default_vertex_buffer(CommandEncoder& encoder) {
    if (const uint32_t cached = default_vertex_buffer_id_cached_.load(std::memory_order_acquire); cached != 0) [[likely]] {
        return cached;
    }
    std::lock_guard lock(objects_mutex_);
    if (default_vertex_buffer_id_ == 0) {
        default_vertex_buffer_id_ = allocate_id();
        emit_device_object(default_vertex_buffer_id_, encoder, [&](CommandEncoder& dst) {
            dst.create_buffer(default_vertex_buffer_id_, GpuBufferUsage::Vertex | GpuBufferUsage::CopyDst,
                              pso::kDefaultVertexBufferBytes);
            const float f[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            const uint32_t u[4] = {0, 0, 0, 1};
            dst.write_buffer(default_vertex_buffer_id_, 0, f, sizeof(f));
            dst.write_buffer(default_vertex_buffer_id_, pso::kDefaultVertexIntOffset, u, sizeof(u));
        });
        default_vertex_buffer_id_cached_.store(default_vertex_buffer_id_, std::memory_order_release);
    }
    return default_vertex_buffer_id_;
}

uint32_t StateBridgeDevice::allocate_root_constants(uint32_t bytes, bool* wrapped, uint64_t* lap) {
    const uint32_t size = align_up(std::max(bytes, 1u), kRootConstantAlignment);
    const AtomicRingCursor::Allocation alloc = ring_cursor_.allocate(size, options_.root_constant_ring_bytes);
    if (wrapped != nullptr) {
        *wrapped = alloc.wrapped;
    }
    if (lap != nullptr) {
        *lap = alloc.lap;
    }
    return alloc.offset;
}

bool StateBridgeDevice::claim_compute_creation(uint32_t pipeline_id) {
    prewarm_barrier();
    std::lock_guard lock(objects_mutex_);
    return emitted_compute_.insert(pipeline_id).second;
}

// ---- Native pipeline prewarm ----

void StateBridgeDevice::set_module_pack_key_resolver(std::function<uint64_t(uint32_t)> resolver) {
    module_pack_key_ = std::move(resolver);
}

void StateBridgeDevice::prewarm_barrier() {
    if (prewarm_sync_.load(std::memory_order_acquire)) {
        std::lock_guard lock(prewarm_mutex_);
    }
}

bool StateBridgeDevice::note_pipeline_reached(uint32_t pipeline_id, const PipelineLayoutRecord* layout,
                                              pso::GraphicsPipelineKey* graphics_key) {
    if (!prewarm_sync_.load(std::memory_order_acquire)) {
        return false;
    }
    PrewarmBuilt built;
    {
        std::lock_guard lock(prewarm_mutex_);  // also waits for a build in progress
        const auto it = prewarm_pipelines_.find(pipeline_id);
        if (it == prewarm_pipelines_.end()) {
            return false;
        }
        built = it->second;
        prewarm_pipelines_.erase(it);
    }
    if (built.layout != layout) {
        if (graphics_key != nullptr) {
            *graphics_key = built.graphics;
        }
        pipeline_prewarm().note_layout_rebuild(built.task);
        return true;
    }
    pipeline_prewarm().note_task_used(built.task);
    return false;
}

bool StateBridgeDevice::describe_layout(const PipelineLayoutRecord* layout, PrewarmPipelineDesc* desc) {
    if (layout == nullptr) {
        desc->has_layout = false;
        return true;
    }
    std::lock_guard lock(objects_mutex_);
    desc->has_layout = true;
    // A mesh layout is described by the layout it extends plus the output group's shape.
    const PipelineLayoutRecord* base = layout;
    if (layout->mesh_base != nullptr) {
        base = layout->mesh_base;
        if (base->mesh_base != nullptr) {
            return false;
        }
        desc->layout.mesh = true;
        desc->layout.mesh_visibility = layout->mesh_spec >> 8;
        desc->layout.mesh_binding_type = static_cast<uint8_t>(layout->mesh_spec & 0xFFu);
    }
    desc->layout.content_id = base->content_id;
    size_t group_count = base->groups.size();
    if (base->rt_arena || base->ro_pack || base->st_spill || base->dyn_heap) {
        // The last group is the runtime-owned group 3 (any combination of rt_arena, ro_pack,
        // st_spill, dyn_heap): replay interns it again from the layout metadata (the groups before
        // it, padding included, are recorded as they are).
        if (group_count == 0 || !base->groups[group_count - 1]->runtime_owned) {
            return false;
        }
        --group_count;
        if (base->rt_arena) {
            desc->layout.rt_arena = true;
            desc->layout.rt_address_sources = base->rt_address_sources;
        }
        if (base->ro_pack) {
            desc->layout.ro_pack = true;
            desc->layout.ro_pack_visibility = base->ro_pack_visibility;
            desc->layout.ro_pack_direct = base->ro_pack_direct;
            desc->layout.ro_pack_entries = base->ro_pack_entries;
        }
        if (base->st_spill) {
            desc->layout.st_spill = true;
            desc->layout.st_spill_visibility = base->st_spill_visibility;
            desc->layout.st_spill_entries = base->st_spill_entries;
        }
        if (base->dyn_heap) {
            desc->layout.dyn_heap = true;
            desc->layout.dyn_heap_extra_arenas =
                std::max<uint8_t>(base->dyn_heap_extra_arenas, base->dyn_heap_arena1 ? 1u : 0u);
            desc->layout.dyn_heap_arena1 = desc->layout.dyn_heap_extra_arenas >= 1u;
        }
    }
    for (size_t i = 0; i < group_count; ++i) {
        const GroupLayoutRecord* g = base->groups[i];
        if (g->runtime_owned) {
            return false;  // bound by the runtime itself and not one of the two shapes replay rebuilds
        }
        GroupLayoutDesc gd;
        gd.content_id = g->header.content_id;
        size_t join = 0;
        for (const GpuBindGroupLayoutEntry& e : g->layout_entries) {
            if (join >= g->joins.size()) {
                return false;
            }
            gd.bindings.push_back(LayoutBinding{e, g->joins[join]});
            join += e.binding_array_size != 0 ? e.binding_array_size : 1;  // arrays hold one join per element
        }
        desc->layout.groups.push_back(std::move(gd));
    }
    return true;
}

void StateBridgeDevice::note_stage_without_pack_key(uint32_t module) {
    PrewarmNoKey cause = PrewarmNoKey::NoModule;
    uint64_t identity = 0;
    if (module != 0) {
        cause = PrewarmNoKey::Runtime;
        std::shared_lock lock(resources_mutex_);
        for (const auto& [id, m] : shader_modules_) {
            if (m == module) {
                identity = id;
                if (mesh_draw_vs_specs_.count(id) != 0) cause = PrewarmNoKey::MeshDraw;
                break;
            }
        }
    }
    pipeline_prewarm().note_no_key(cause, identity);
}

void StateBridgeDevice::record_graphics_pipeline(const pso::GraphicsPipelineKey& key, uint32_t vs_module,
                                                 uint32_t fs_module, const PipelineLayoutRecord* layout) {
    if (!module_pack_key_) {
        return;
    }
    PrewarmPipelineDesc d;
    d.kind = kPrewarmKindGraphics;
    d.pack_key0 = module_pack_key_(vs_module);
    d.pack_key1 = fs_module != 0 ? module_pack_key_(fs_module) : 0;
    if (d.pack_key0 == 0 && fs_module != 0 && d.pack_key1 != 0) {
        std::shared_lock lock(resources_mutex_);
        if (const auto it = mesh_draw_vs_specs_.find(key.vs_shader);
            it != mesh_draw_vs_specs_.end() && valid_mesh_output_layout(MeshOutputLayout{
                                                   it->second.max_vertices, it->second.max_primitives,
                                                   it->second.vertex_words})) {
            d.has_mesh_vs = true;
            d.mesh_vs_output = {it->second.max_vertices, it->second.max_primitives, it->second.vertex_words};
            d.mesh_vs_has_remap = it->second.has_remap;
            d.mesh_vs_remap = it->second.remap;
            d.pack_key0 = d.pack_key1;
            d.pack_key1 = 0;
        }
    }
    if (d.pack_key0 == 0 || (!d.has_mesh_vs && fs_module != 0 && d.pack_key1 == 0)) {
        note_stage_without_pack_key(d.pack_key0 == 0 ? vs_module : fs_module);
        return;  // a stage that is not a pack module cannot be rebuilt from the warm list
    }
    if (!describe_layout(layout, &d)) {
        pipeline_prewarm().note_unrecorded(PrewarmUnrecorded::Layout, d.pack_key0, d.pack_key1);
        return;
    }
    d.graphics = key;
    pipeline_prewarm().note_title_pipeline_full(d.kind, d.pack_key0, d.pack_key1, encode_prewarm_pipeline_desc(d));
}

void StateBridgeDevice::record_compute_pipeline(const pso::ComputePipelineKey& key, uint32_t cs_module,
                                                const PipelineLayoutRecord* layout) {
    if (!module_pack_key_) {
        return;
    }
    PrewarmPipelineDesc d;
    d.kind = kPrewarmKindCompute;
    d.pack_key0 = module_pack_key_(cs_module);
    if (d.pack_key0 == 0) {
        note_stage_without_pack_key(cs_module);
        return;
    }
    if (!describe_layout(layout, &d)) {
        pipeline_prewarm().note_unrecorded(PrewarmUnrecorded::Layout, d.pack_key0);
        return;
    }
    d.compute = key;
    pipeline_prewarm().note_title_pipeline_full(d.kind, d.pack_key0, 0, encode_prewarm_pipeline_desc(d));
}

PrewarmPipelineResult StateBridgeDevice::prewarm_pipeline(const PrewarmPipelineDesc& desc, uint32_t vs_module_id,
                                                          uint32_t fs_module_id, uint32_t task_id,
                                                          const std::function<void(CommandEncoder&)>& submit) {
    const bool compute = desc.kind == kPrewarmKindCompute;
    if (vs_module_id == 0 ||
        (!compute && ((desc.has_mesh_vs && desc.pack_key0 != 0) || (!desc.has_mesh_vs && desc.pack_key1 != 0)) &&
         fs_module_id == 0)) {
        return PrewarmPipelineResult::FailedModule;
    }
    // Held from the pipeline cache lookup to the submit of the creation packets: a title request that finds
    // the pipeline (or its layout) already there waits here first (prewarm_barrier / note_pipeline_reached).
    std::lock_guard prewarm_lock(prewarm_mutex_);
    PipelineLayoutRecord* layout = nullptr;
    if (desc.has_layout) {
        PipelineLayoutDesc copy = desc.layout;
        {
            std::lock_guard lock(objects_mutex_);
            layout = intern_pipeline_layout_locked(copy);
        }
        if (layout != nullptr && copy.mesh) {
            layout = mesh_layout(layout, copy.mesh_visibility, copy.mesh_binding_type);  // takes the lock itself
        }
        if (layout == nullptr) {
            return PrewarmPipelineResult::FailedLayout;
        }
        std::lock_guard lock(objects_mutex_);
        // A layout (or one of its groups) a title list already emitted may still sit unsubmitted in that
        // list: a pipeline creation submitted now could reach the worker before it. The title got there
        // first anyway.
        if ((layout->emitted.load(std::memory_order_relaxed) && !layout->emitted_by_prewarm) ||
            std::any_of(layout->groups.begin(), layout->groups.end(),
                        [](const GroupLayoutRecord* g) { return g->emitted && !g->emitted_by_prewarm; })) {
            return PrewarmPipelineResult::Lost;
        }
    }
    uint32_t pipeline_id = 0;
    if (compute) {
        pipeline_id = pipeline_cache_->acquire(desc.compute).pipeline_id;
        std::lock_guard lock(objects_mutex_);
        if (pipeline_id == 0 || !emitted_compute_.insert(pipeline_id).second) {
            return pipeline_id == 0 ? PrewarmPipelineResult::FailedCreate : PrewarmPipelineResult::Lost;
        }
    } else {
        const pso::CacheLookup lookup = pipeline_cache_->acquire(desc.graphics);
        if (!lookup.created) {
            pipeline_cache_->release(desc.graphics);  // the title (or an earlier build) created it
            return PrewarmPipelineResult::Lost;
        }
        pipeline_id = lookup.pipeline_id;
    }
    CommandEncoder enc;
    if (layout != nullptr) {
        ensure_layout_emitted_impl(layout, enc, true);
    }
    const uint32_t layout_id = layout != nullptr ? layout->id : 0;
    if (compute) {
        GpuCreateComputePipeline2Payload payload{};
        payload.id = pipeline_id;
        payload.cs_module_id = vs_module_id;
        payload.pipeline_layout_id = layout_id;
        std::memcpy(&payload.key, &desc.compute, sizeof(payload.key));
        enc.emit_packet(GpuOpcode::CreateComputePipeline2, &payload, sizeof(payload));
    } else {
        GpuCreateRenderPipeline2Payload payload{};
        payload.id = pipeline_id;
        payload.vs_module_id = vs_module_id;
        payload.fs_module_id = fs_module_id;
        payload.pipeline_layout_id = layout_id;
        std::memcpy(&payload.key, &desc.graphics, sizeof(payload.key));
        sanitize_render_pipeline_key(&payload.key, options_.features);
        enc.emit_packet(GpuOpcode::CreateRenderPipeline2, &payload, sizeof(payload));
    }
    submit(enc);
    PrewarmBuilt& built = prewarm_pipelines_[pipeline_id];
    built.task = task_id;
    built.layout = layout;
    built.graphics = desc.graphics;
    return PrewarmPipelineResult::Built;
}

// ---- #482: storage views through an intermediate texture of the stage's storage format ----
// Format classification and WGSL generators live in gpu/int_storage_redirect.h.

void StateBridgeDevice::flush_retired_locked(CommandEncoder& encoder) {
    for (const uint32_t id : retired_ids_) {
        destroy_or_defer_resource(id, encoder);
    }
    retired_ids_.clear();
}

namespace {

template <typename Map, typename Deque, typename Key>
void touch_bounded_group_lru(Map& map, Deque& lru, uint64_t& tick, const Key& key, size_t max_entries,
                             std::vector<uint32_t>* evicted) {
    auto it = map.find(key);
    if (it != map.end()) {
        it->second.tick = ++tick;
        lru.emplace_back(it->second.tick, key);
    }
    while (map.size() > max_entries && !lru.empty()) {
        const auto [entry_tick, victim_key] = lru.front();
        lru.pop_front();
        const auto vit = map.find(victim_key);
        if (vit == map.end() || vit->second.tick != entry_tick || victim_key == key) {
            continue;
        }
        if (evicted != nullptr && vit->second.id != 0) {
            evicted->push_back(vit->second.id);
        }
        map.erase(vit);
    }
    if (lru.size() > max_entries * 4u) {
        Deque kept;
        for (const auto& [entry_tick, k] : lru) {
            const auto fit = map.find(k);
            if (fit != map.end() && fit->second.tick == entry_tick) {
                kept.emplace_back(entry_tick, k);
            }
        }
        lru.swap(kept);
    }
}

}  // namespace

std::vector<uint32_t> StateBridgeDevice::retire_intermediates(uint32_t resource_id) {
    return retire_intermediates(std::span<const uint32_t>(&resource_id, 1));
}

std::vector<uint32_t> StateBridgeDevice::retire_intermediates(std::span<const uint32_t> resource_ids) {
    std::vector<uint32_t> retired_intermediates;
    std::vector<uint32_t> to_defer;
    uint64_t conversion_retired = 0;
    {
        // One pass over each map for the whole batch: an LRU reclaim retires hundreds of textures, and
        // a walk per texture kept the reclaim ~200 ms under address_textures_mutex_ (#2419).
        const std::unordered_set<uint32_t> ids(resource_ids.begin(), resource_ids.end());
        std::lock_guard lock(objects_mutex_);
        std::unordered_set<uint32_t> gone(ids);
        for (auto it = intermediates_.begin(); it != intermediates_.end();) {
            if (ids.count(it->first.resource_id) != 0) {
                gone.insert(it->second);
                intermediate_use_.erase(it->second);
                retired_intermediates.push_back(it->second);
                to_defer.push_back(it->second);
                it = intermediates_.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = conversion_groups_.begin(); it != conversion_groups_.end();) {
            if (gone.count(it->first.src) != 0 || gone.count(it->first.dst) != 0) {
                to_defer.push_back(it->second.id);
                ++conversion_retired;
                it = conversion_groups_.erase(it);
            } else {
                ++it;
            }
        }
        atomic_image_cache_.retire_textures(ids, &retired_intermediates, &to_defer);
    }
    if (conversion_retired != 0) {
        bind_group_budget_.record_copy_destroyed(conversion_retired);
    }
    for (const uint32_t id : to_defer) {
        defer_destroy_resource(id);
    }
    return retired_intermediates;
}

uint32_t StateBridgeDevice::intermediate_storage_texture(uint32_t resource_id, const TextureInfo& info,
                                                         uint8_t format, CommandEncoder& encoder,
                                                         bool stencil_plane, uint32_t mip) {
    std::lock_guard lock(objects_mutex_);
    flush_retired_locked(encoder);
    uint32_t& id =
        intermediates_[IntermediateKey{resource_id, format, static_cast<uint8_t>(stencil_plane ? 1 : 0), {}}];
    if (id == 0) {
        id = allocate_id();
        GpuCreateTexture2Payload p{};
        p.id = id;
        p.width = std::max(info.width, 1u);
        p.height = std::max(info.height, 1u);
        p.depth_or_layers = std::max(info.depth_or_array_size, 1u);
        p.mip_levels = std::max(info.mip_levels, 1u);
        p.sample_count = 1;
        p.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::StorageBinding;
        p.dimension = static_cast<uint8_t>(info.dimension);
        p.format = format;
        emit_device_object(id, encoder, [&](CommandEncoder& dst) {
            dst.emit_packet(GpuOpcode::CreateTexture2, &p, sizeof(p));
        });
    }
    IntermediateUse& use = intermediate_use_[id];
    use.mips |= mip < 32 ? 1u << mip : 0u;
    use.used = true;
    return id;
}

void StateBridgeDevice::note_intermediates_used(std::span<const uint32_t> ids) {
    std::lock_guard lock(objects_mutex_);
    for (const uint32_t id : ids) {
        if (const auto it = intermediate_use_.find(id); it != intermediate_use_.end()) it->second.used = true;
    }
}

void StateBridgeDevice::age_intermediates() {
    std::lock_guard lock(objects_mutex_);
    for (auto& kv : intermediate_use_) {
        kv.second.idle_samples = kv.second.used ? 0u : kv.second.idle_samples + 1u;
        kv.second.used = false;
    }
}

StateBridgeDevice::StorageConversionPipeline StateBridgeDevice::storage_conversion_pipeline(
    uint8_t dst_format, uint8_t dimension, CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    StorageConversionPipeline& c = conversion_pipelines_[uint32_t{dst_format} << 8 | dimension];
    if (c.pipeline == 0) {
        GpuBindGroupLayoutEntry entries[2] = {};
        entries[0].binding = 0;
        entries[0].visibility = GpuShaderStageBits::Compute;
        entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        entries[0].binding_type = static_cast<uint8_t>(storage_sample_type_for_format(dst_format));
        entries[0].view_dimension = dimension;
        entries[1].binding = 1;
        entries[1].visibility = GpuShaderStageBits::Compute;
        entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        entries[1].binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        entries[1].view_dimension = dimension;
        entries[1].storage_format = dst_format;
        c.group_layout = allocate_id();
        emit_device_object(c.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.group_layout;
            layout.entry_count = 2;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        c.pipeline = allocate_id();
        emit_device_object(c.pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute, storage_conversion_wgsl(dst_format, dimension));
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload p{};
            p.id = c.pipeline;
            p.cs_module_id = module;
            p.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &p, sizeof(p));
        });
    }
    return c;
}

uint32_t StateBridgeDevice::storage_conversion_group(const StorageConversionPipeline& pipeline, uint8_t dimension,
                                                     uint32_t src, uint8_t src_format, uint32_t dst,
                                                     uint8_t dst_format, uint32_t mip, uint32_t base_layer,
                                                     uint32_t layer_count, CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        const ConversionGroupKey key{pipeline.group_layout, src, dst, mip, base_layer, layer_count};
        BoundedGroupEntry& slot = conversion_groups_[key];
        const bool reused = slot.id != 0;
        if (!reused) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[2] = {};
            const uint32_t ids[2] = {src, dst};
            const uint8_t formats[2] = {src_format, dst_format};
            for (uint32_t i = 0; i < 2; ++i) {
                e[i].binding = i;
                e[i].resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
                e[i].resource_id = ids[i];
                e[i].view.format = formats[i];
                e[i].view.dimension = dimension;
                e[i].view.base_mip_level = static_cast<uint16_t>(mip);
                e[i].view.mip_level_count = 1;
                e[i].view.base_array_layer = base_layer;
                e[i].view.array_layer_count = layer_count;
            }
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = pipeline.group_layout;
            g.entry_count = 2;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& out) {
                out.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        } else {
            bind_group_budget_.record_copy_reused();
        }
        id = slot.id;
        touch_bounded_group_lru(conversion_groups_, conversion_group_lru_, conversion_group_tick_, key,
                                kMaxConversionBindGroups, &evicted);
    }
    if (!evicted.empty()) {
        bind_group_budget_.record_copy_destroyed(evicted.size());
        for (const uint32_t old_id : evicted) {
            defer_destroy_resource(old_id);
        }
    }
    return id;
}

StateBridgeDevice::StorageConversionPipeline StateBridgeDevice::storage_render_out_pipeline(
    uint8_t target_format, CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    StorageConversionPipeline& c = render_out_pipelines_[target_format];
    if (c.pipeline == 0) {
        GpuBindGroupLayoutEntry entry{};
        entry.binding = 0;
        entry.visibility = GpuShaderStageBits::Fragment;
        entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        entry.binding_type = static_cast<uint8_t>(storage_sample_type_for_format(target_format));
        entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        c.group_layout = allocate_id();
        emit_device_object(c.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.group_layout;
            layout.entry_count = 1;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), &entry, sizeof(entry));
        });
        c.pipeline = allocate_id();
        emit_device_object(c.pipeline, encoder, [&](CommandEncoder& dst) {
            const std::string wgsl = storage_render_out_wgsl(target_format);
            const uint32_t vs = allocate_id();
            const uint32_t fs = allocate_id();
            dst.create_shader_module(vs, GpuShaderStage::Vertex, wgsl);
            dst.create_shader_module(fs, GpuShaderStage::Fragment, wgsl);
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
            GpuCreateRenderPipeline2Payload p{};
            p.id = c.pipeline;
            p.vs_module_id = vs;
            p.fs_module_id = fs;
            p.pipeline_layout_id = pl.id;
            GpuRenderPipelineKey& k = p.key;
            k.ps_shader = 1;
            k.color_target_count = 1;
            k.color_targets[0].format = target_format;
            k.color_targets[0].write_mask = 0xFu;
            k.primitive.topology = static_cast<uint8_t>(GpuPrimitiveTopology::TriangleList);
            k.multisample.count = 1;
            k.multisample.mask = 0xFFFFFFFFu;
            sanitize_render_pipeline_key(&k, options_.features);
            dst.emit_packet(GpuOpcode::CreateRenderPipeline2, &p, sizeof(p));
        });
    }
    return c;
}

uint32_t StateBridgeDevice::storage_render_out_group(uint32_t layout, uint32_t intermediate,
                                                     uint8_t intermediate_format, uint32_t target_texture,
                                                     uint32_t mip, uint32_t layer, CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        const ConversionGroupKey key{layout, intermediate, target_texture, mip, layer, 1u};
        BoundedGroupEntry& slot = conversion_groups_[key];
        const bool reused = slot.id != 0;
        if (!reused) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e{};
            e.binding = 0;
            e.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
            e.resource_id = intermediate;
            e.view.format = intermediate_format;
            e.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
            e.view.base_mip_level = static_cast<uint16_t>(mip);
            e.view.mip_level_count = 1;
            e.view.base_array_layer = layer;
            e.view.array_layer_count = 1;
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = layout;
            g.entry_count = 1;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), &e, sizeof(e));
            });
        } else {
            bind_group_budget_.record_copy_reused();
        }
        id = slot.id;
        touch_bounded_group_lru(conversion_groups_, conversion_group_lru_, conversion_group_tick_, key,
                                kMaxConversionBindGroups, &evicted);
    }
    if (!evicted.empty()) {
        bind_group_budget_.record_copy_destroyed(evicted.size());
        for (const uint32_t old_id : evicted) {
            defer_destroy_resource(old_id);
        }
    }
    return id;
}

// ---- Backlog 35: colour twins of depth planes written by compute ----
// Format classification and WGSL generators live in gpu/depth_twin_helpers.h.

StateBridgeDevice::DepthTwinPipelines StateBridgeDevice::depth_twin_pipelines(uint8_t depth_format,
                                                                              uint8_t twin_format,
                                                                              CommandEncoder& encoder,
                                                                              DepthTwinEncoding encoding) {
    std::lock_guard lock(objects_mutex_);
    if (twin_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R16Uint) ||
        depth_format == static_cast<uint8_t>(pso::WgpuTextureFormat::Depth16Unorm)) {
        encoding = DepthTwinEncoding::Unorm16;
    }
    const uint32_t key =
        (uint32_t{static_cast<uint8_t>(encoding)} << 16) | (uint32_t{depth_format} << 8) | twin_format;
    DepthTwinPipelines& c = depth_twin_pipelines_[key];
    if (c.in_pipeline != 0) {
        return c;
    }
    const bool uint_twin = is_uint_depth_twin_format(twin_format);
    // depth -> twin: a compute pass sampling the depth aspect, storing into the twin.
    {
        GpuBindGroupLayoutEntry entries[2] = {};
        entries[0].binding = 0;
        entries[0].visibility = GpuShaderStageBits::Compute;
        entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        entries[0].binding_type = static_cast<uint8_t>(GpuTextureSampleType::Depth);
        entries[0].view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        entries[1].binding = 1;
        entries[1].visibility = GpuShaderStageBits::Compute;
        entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        entries[1].binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        entries[1].view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        entries[1].storage_format = twin_format;
        c.in_layout = allocate_id();
        emit_device_object(c.in_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.in_layout;
            layout.entry_count = 2;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        c.in_pipeline = allocate_id();
        emit_device_object(c.in_pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute,
                                     depth_twin_in_wgsl(twin_format, encoding));
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.in_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload p{};
            p.id = c.in_pipeline;
            p.cs_module_id = module;
            p.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &p, sizeof(p));
        });
    }
    // twin -> depth: a fullscreen triangle whose fragment writes frag_depth from the twin.
    {
        GpuBindGroupLayoutEntry entry{};
        entry.binding = 0;
        entry.visibility = GpuShaderStageBits::Fragment;
        entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        entry.binding_type = static_cast<uint8_t>(uint_twin ? GpuTextureSampleType::Uint
                                                            : GpuTextureSampleType::UnfilterableFloat);
        entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        c.out_layout = allocate_id();
        emit_device_object(c.out_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.out_layout;
            layout.entry_count = 1;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), &entry, sizeof(entry));
        });
        c.out_pipeline = allocate_id();
        emit_device_object(c.out_pipeline, encoder, [&](CommandEncoder& dst) {
            const std::string wgsl = depth_twin_out_wgsl(twin_format, encoding);
            const uint32_t vs = allocate_id();
            const uint32_t fs = allocate_id();
            dst.create_shader_module(vs, GpuShaderStage::Vertex, wgsl);
            dst.create_shader_module(fs, GpuShaderStage::Fragment, wgsl);
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.out_layout, sizeof(uint32_t));
            GpuCreateRenderPipeline2Payload p{};
            p.id = c.out_pipeline;
            p.vs_module_id = vs;
            p.fs_module_id = fs;
            p.pipeline_layout_id = pl.id;
            GpuRenderPipelineKey& k = p.key;
            k.ps_shader = 1;
            k.color_target_count = 0;
            k.depth_stencil.format = depth_format;
            k.depth_stencil.depth_write_enabled = 1;
            k.depth_stencil.depth_compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
            k.depth_stencil.stencil_front.compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
            k.depth_stencil.stencil_back.compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
            k.primitive.topology = static_cast<uint8_t>(GpuPrimitiveTopology::TriangleList);
            k.multisample.count = 1;
            k.multisample.mask = 0xFFFFFFFFu;
            dst.emit_packet(GpuOpcode::CreateRenderPipeline2, &p, sizeof(p));
        });
    }
    return c;
}

uint32_t StateBridgeDevice::depth_twin_group(uint32_t layout, uint32_t depth_texture, uint32_t twin,
                                             bool into_twin, uint8_t twin_format, uint32_t mip, uint32_t layer,
                                             CommandEncoder& encoder, bool stencil_plane) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        // Shares the conversion groups' map (so retiring either texture drops it): the layout id tells
        // the two directions apart, the key's mip / layer slots name the subresource.
        const ConversionGroupKey key{
            layout, into_twin ? depth_texture : twin, into_twin ? twin : depth_texture, mip, layer, 1};
        BoundedGroupEntry& slot = conversion_groups_[key];
        const bool reused = slot.id != 0;
        if (!reused) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[2] = {};
            uint32_t count = 1;
            e[0].binding = 0;
            e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
            e[0].view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
            e[0].view.base_mip_level = static_cast<uint16_t>(mip);
            e[0].view.mip_level_count = 1;
            e[0].view.base_array_layer = layer;
            e[0].view.array_layer_count = 1;
            if (into_twin) {
                e[0].resource_id = depth_texture;
                e[0].view.aspect = static_cast<uint8_t>(stencil_plane ? GpuTextureAspect::StencilOnly
                                                                      : GpuTextureAspect::DepthOnly);
                e[1] = e[0];
                e[1].binding = 1;
                e[1].resource_id = twin;
                e[1].view.format = twin_format;
                e[1].view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
                count = 2;
            } else {
                e[0].resource_id = twin;
                e[0].view.format = twin_format;
            }
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = layout;
            g.entry_count = count;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, count * sizeof(GpuBindGroupEntry2));
            });
        } else {
            bind_group_budget_.record_copy_reused();
        }
        id = slot.id;
        touch_bounded_group_lru(conversion_groups_, conversion_group_lru_, conversion_group_tick_, key,
                                kMaxConversionBindGroups, &evicted);
    }
    if (!evicted.empty()) {
        bind_group_budget_.record_copy_destroyed(evicted.size());
        for (const uint32_t old_id : evicted) {
            defer_destroy_resource(old_id);
        }
    }
    return id;
}

// Backlog 35, stencil plane WGSL helpers live in gpu/depth_twin_helpers.h.

StateBridgeDevice::StencilTwinPipelines StateBridgeDevice::stencil_twin_pipelines(uint8_t depth_format,
                                                                                  uint8_t twin_format,
                                                                                  CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    StencilTwinPipelines& c = stencil_twin_pipelines_[uint32_t{depth_format} << 8 | twin_format];
    if (c.in_pipeline != 0) {
        return c;
    }
    {
        GpuBindGroupLayoutEntry entries[2] = {};
        entries[0].binding = 0;
        entries[0].visibility = GpuShaderStageBits::Compute;
        entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        entries[0].binding_type = static_cast<uint8_t>(GpuTextureSampleType::Uint);
        entries[0].view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        entries[1].binding = 1;
        entries[1].visibility = GpuShaderStageBits::Compute;
        entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        entries[1].binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        entries[1].view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        entries[1].storage_format = twin_format;
        c.in_layout = allocate_id();
        emit_device_object(c.in_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.in_layout;
            layout.entry_count = 2;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        c.in_pipeline = allocate_id();
        emit_device_object(c.in_pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute, stencil_twin_in_wgsl(twin_format));
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.in_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload p{};
            p.id = c.in_pipeline;
            p.cs_module_id = module;
            p.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &p, sizeof(p));
        });
    }
    {
        GpuBindGroupLayoutEntry entry{};
        entry.binding = 0;
        entry.visibility = GpuShaderStageBits::Fragment;
        entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        entry.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Uint);
        entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        c.out_layout = allocate_id();
        emit_device_object(c.out_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.out_layout;
            layout.entry_count = 1;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), &entry, sizeof(entry));
        });
        for (uint32_t bit = 0; bit < 8; ++bit) {
            c.out_pipeline[bit] = allocate_id();
            emit_device_object(c.out_pipeline[bit], encoder, [&](CommandEncoder& dst) {
                const std::string wgsl = stencil_twin_out_wgsl(bit);
                const uint32_t vs = allocate_id();
                const uint32_t fs = allocate_id();
                dst.create_shader_module(vs, GpuShaderStage::Vertex, wgsl);
                dst.create_shader_module(fs, GpuShaderStage::Fragment, wgsl);
                GpuCreatePipelineLayoutPayload pl{};
                pl.id = allocate_id();
                pl.bind_group_layout_count = 1;
                dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.out_layout, sizeof(uint32_t));
                GpuCreateRenderPipeline2Payload p{};
                p.id = c.out_pipeline[bit];
                p.vs_module_id = vs;
                p.fs_module_id = fs;
                p.pipeline_layout_id = pl.id;
                GpuRenderPipelineKey& k = p.key;
                k.ps_shader = 1;
                k.color_target_count = 0;
                k.depth_stencil.format = depth_format;
                k.depth_stencil.depth_write_enabled = 0;  // the depth plane is read-only in this pass
                k.depth_stencil.depth_compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
                GpuStencilFaceKey face{};
                face.compare = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
                face.fail_op = static_cast<uint8_t>(pso::WgpuStencilOperation::Keep);
                face.depth_fail_op = static_cast<uint8_t>(pso::WgpuStencilOperation::Keep);
                face.pass_op = static_cast<uint8_t>(pso::WgpuStencilOperation::Replace);
                k.depth_stencil.stencil_front = face;
                k.depth_stencil.stencil_back = face;
                k.depth_stencil.stencil_read_mask = 0xFFu;
                k.depth_stencil.stencil_write_mask = 1u << bit;
                k.primitive.topology = static_cast<uint8_t>(GpuPrimitiveTopology::TriangleList);
                k.multisample.count = 1;
                k.multisample.mask = 0xFFFFFFFFu;
                dst.emit_packet(GpuOpcode::CreateRenderPipeline2, &p, sizeof(p));
            });
        }
    }
    return c;
}

// G66 ExecuteIndirect clamp / root-constant WGSL builders and mesh pipeline layout / vertex shader
// helpers live in runtime/gpu/state_bridge_mesh_indirect.cpp.

namespace {

bool same_rt_blend_desc(const pso::D3D12RenderTargetBlendDesc& a, const pso::D3D12RenderTargetBlendDesc& b) noexcept {
    return a.BlendEnable == b.BlendEnable && a.LogicOpEnable == b.LogicOpEnable && a.SrcBlend == b.SrcBlend &&
           a.DestBlend == b.DestBlend && a.BlendOp == b.BlendOp && a.SrcBlendAlpha == b.SrcBlendAlpha &&
           a.DestBlendAlpha == b.DestBlendAlpha && a.BlendOpAlpha == b.BlendOpAlpha && a.LogicOp == b.LogicOp &&
           a.RenderTargetWriteMask == b.RenderTargetWriteMask;
}

bool same_depth_stencil_op(const pso::D3D12DepthStencilOpDesc& a, const pso::D3D12DepthStencilOpDesc& b) noexcept {
    return a.StencilFailOp == b.StencilFailOp && a.StencilDepthFailOp == b.StencilDepthFailOp &&
           a.StencilPassOp == b.StencilPassOp && a.StencilFunc == b.StencilFunc;
}

uint64_t hash_depth_stencil_op(uint64_t h, const pso::D3D12DepthStencilOpDesc& op) noexcept {
    const uint64_t packed = (static_cast<uint64_t>(op.StencilFailOp) << 24) |
                            (static_cast<uint64_t>(op.StencilDepthFailOp) << 16) |
                            (static_cast<uint64_t>(op.StencilPassOp) << 8) | static_cast<uint64_t>(op.StencilFunc);
    return hash_combine64(h, packed);
}

}  // namespace

bool StateBridgeDevice::MeshDrawState::operator==(const MeshDrawState& o) const noexcept {
    if (ds != o.ds || hs != o.hs || gs != o.gs || as != o.as || ms != o.ms || ps_output_mask != o.ps_output_mask ||
        stream_output_enabled != o.stream_output_enabled || sample_mask != o.sample_mask ||
        ib_strip_cut_value != o.ib_strip_cut_value || primitive_topology_type != o.primitive_topology_type ||
        num_render_targets != o.num_render_targets || dsv_format != o.dsv_format ||
        sample_desc.Count != o.sample_desc.Count || sample_desc.Quality != o.sample_desc.Quality) {
        return false;
    }
    if (blend_state.AlphaToCoverageEnable != o.blend_state.AlphaToCoverageEnable ||
        blend_state.IndependentBlendEnable != o.blend_state.IndependentBlendEnable) {
        return false;
    }
    for (uint32_t i = 0; i < pso::kD3D12SimultaneousRenderTargetCount; ++i) {
        if (rtv_formats[i] != o.rtv_formats[i] ||
            !same_rt_blend_desc(blend_state.RenderTarget[i], o.blend_state.RenderTarget[i])) {
            return false;
        }
    }
    const pso::D3D12RasterizerDesc& ra = rasterizer_state;
    const pso::D3D12RasterizerDesc& rb = o.rasterizer_state;
    if (ra.FillMode != rb.FillMode || ra.CullMode != rb.CullMode ||
        ra.FrontCounterClockwise != rb.FrontCounterClockwise || ra.DepthBias != rb.DepthBias ||
        sanitize_depth_bias_bits(ra.DepthBiasClamp) != sanitize_depth_bias_bits(rb.DepthBiasClamp) ||
        sanitize_depth_bias_bits(ra.SlopeScaledDepthBias) != sanitize_depth_bias_bits(rb.SlopeScaledDepthBias) ||
        ra.DepthClipEnable != rb.DepthClipEnable || ra.MultisampleEnable != rb.MultisampleEnable ||
        ra.AntialiasedLineEnable != rb.AntialiasedLineEnable || ra.ForcedSampleCount != rb.ForcedSampleCount ||
        ra.ConservativeRaster != rb.ConservativeRaster) {
        return false;
    }
    const pso::D3D12DepthStencilDesc& da = depth_stencil_state;
    const pso::D3D12DepthStencilDesc& db = o.depth_stencil_state;
    return da.DepthEnable == db.DepthEnable && da.DepthWriteMask == db.DepthWriteMask && da.DepthFunc == db.DepthFunc &&
           da.StencilEnable == db.StencilEnable && da.StencilReadMask == db.StencilReadMask &&
           da.StencilWriteMask == db.StencilWriteMask && same_depth_stencil_op(da.FrontFace, db.FrontFace) &&
           same_depth_stencil_op(da.BackFace, db.BackFace) && da.DepthBoundsTestEnable == db.DepthBoundsTestEnable;
}

size_t StateBridgeDevice::MeshDrawStateHash::operator()(const MeshDrawState& s) const noexcept {
    uint64_t h = splitmix64(s.ds ^ s.hs ^ s.gs);
    h = hash_combine64(h, s.as);
    h = hash_combine64(h, s.ms);
    h = hash_combine64(h, (uint64_t{s.ps_output_mask} << 32) | s.sample_mask);
    h = hash_combine64(h, (uint64_t{s.stream_output_enabled ? 1u : 0u} << 48) |
                              (static_cast<uint64_t>(s.ib_strip_cut_value) << 40) |
                              (static_cast<uint64_t>(s.primitive_topology_type) << 32) | s.num_render_targets);
    h = hash_combine64(h, (static_cast<uint64_t>(s.dsv_format) << 32) | (uint64_t{s.sample_desc.Count} << 16) |
                              s.sample_desc.Quality);
    h = hash_combine64(h, (uint64_t{s.blend_state.AlphaToCoverageEnable ? 1u : 0u} << 1) |
                              (s.blend_state.IndependentBlendEnable ? 1u : 0u));
    for (uint32_t i = 0; i < pso::kD3D12SimultaneousRenderTargetCount; ++i) {
        const pso::D3D12RenderTargetBlendDesc& rt = s.blend_state.RenderTarget[i];
        h = hash_combine64(h, static_cast<uint64_t>(s.rtv_formats[i]));
        uint64_t b = (uint64_t{rt.BlendEnable ? 1u : 0u} << 56) | (uint64_t{rt.LogicOpEnable ? 1u : 0u} << 55) |
                     (static_cast<uint64_t>(rt.SrcBlend) << 48) | (static_cast<uint64_t>(rt.DestBlend) << 40) |
                     (static_cast<uint64_t>(rt.BlendOp) << 32) | (static_cast<uint64_t>(rt.SrcBlendAlpha) << 24) |
                     (static_cast<uint64_t>(rt.DestBlendAlpha) << 16) | (static_cast<uint64_t>(rt.BlendOpAlpha) << 8) |
                     static_cast<uint64_t>(rt.RenderTargetWriteMask);
        h = hash_combine64(h, b ^ (static_cast<uint64_t>(rt.LogicOp) << 57));
    }
    const pso::D3D12RasterizerDesc& r = s.rasterizer_state;
    h = hash_combine64(h, (static_cast<uint64_t>(r.FillMode) << 40) | (static_cast<uint64_t>(r.CullMode) << 32) |
                              static_cast<uint32_t>(r.DepthBias));
    h = hash_combine64(h, (uint64_t{sanitize_depth_bias_bits(r.DepthBiasClamp)} << 32) |
                              sanitize_depth_bias_bits(r.SlopeScaledDepthBias));
    h = hash_combine64(h, (uint64_t{r.FrontCounterClockwise ? 1u : 0u} << 36) |
                              (uint64_t{r.DepthClipEnable ? 1u : 0u} << 35) |
                              (uint64_t{r.MultisampleEnable ? 1u : 0u} << 34) |
                              (uint64_t{r.AntialiasedLineEnable ? 1u : 0u} << 33) |
                              (static_cast<uint64_t>(r.ConservativeRaster) << 32) | r.ForcedSampleCount);
    const pso::D3D12DepthStencilDesc& d = s.depth_stencil_state;
    h = hash_combine64(h, (uint64_t{d.DepthEnable ? 1u : 0u} << 40) |
                              (static_cast<uint64_t>(d.DepthWriteMask) << 32) |
                              (static_cast<uint64_t>(d.DepthFunc) << 24) | (uint64_t{d.StencilEnable ? 1u : 0u} << 20) |
                              (uint64_t{d.DepthBoundsTestEnable ? 1u : 0u} << 19) |
                              (uint64_t{d.StencilReadMask} << 8) | d.StencilWriteMask);
    h = hash_depth_stencil_op(h, d.FrontFace);
    h = hash_depth_stencil_op(h, d.BackFace);
    return static_cast<size_t>(h);
}

StateBridgeDevice::SharedMeshDrawState StateBridgeDevice::intern_mesh_draw_state(
    const pso::D3D12GraphicsPsoDesc& sanitized_desc) {
    MeshDrawState key{};
    key.ds = sanitized_desc.ds;
    key.hs = sanitized_desc.hs;
    key.gs = sanitized_desc.gs;
    key.as = sanitized_desc.as;
    key.ms = sanitized_desc.ms;
    key.ps_output_mask = sanitized_desc.ps_output_mask;
    key.stream_output_enabled = sanitized_desc.stream_output_enabled;
    key.blend_state = sanitized_desc.BlendState;
    key.sample_mask = sanitized_desc.SampleMask;
    key.rasterizer_state = sanitized_desc.RasterizerState;
    key.depth_stencil_state = sanitized_desc.DepthStencilState;
    key.ib_strip_cut_value = sanitized_desc.IBStripCutValue;
    key.primitive_topology_type = sanitized_desc.PrimitiveTopologyType;
    key.num_render_targets = sanitized_desc.NumRenderTargets;
    for (uint32_t i = 0; i < pso::kD3D12SimultaneousRenderTargetCount; ++i) {
        key.rtv_formats[i] = sanitized_desc.RTVFormats[i];
    }
    key.dsv_format = sanitized_desc.DSVFormat;
    key.sample_desc = sanitized_desc.SampleDesc;

    std::lock_guard lock(mesh_draw_state_cache_->mutex);
    auto& slot = mesh_draw_state_cache_->entries[key];
    if (auto existing = slot.lock()) {
        return existing;
    }
    std::weak_ptr<MeshDrawStateCache> weak_cache = mesh_draw_state_cache_;
    auto* raw = new MeshDrawState(key);
    SharedMeshDrawState sp(raw, [weak_cache](const MeshDrawState* ptr) {
        if (auto cache = weak_cache.lock()) {
            std::lock_guard cache_lock(cache->mutex);
            const auto it = cache->entries.find(*ptr);
            if (it != cache->entries.end() && it->second.expired()) {
                cache->entries.erase(it);
            }
        }
        delete ptr;
    });
    slot = sp;
    return sp;
}

    // ensure_mesh_pipeline_materialized lives in runtime/gpu/state_bridge_mesh_indirect.cpp.

std::unique_ptr<MeshPipelineState> StateBridgeDevice::create_mesh_pipeline_state(
    const pso::D3D12GraphicsPsoDesc& draw_desc, uint64_t mesh_shader, const MeshOutputLayout& output,
    const d3d::RootSignature* root_signature) {
    std::unique_ptr<MeshPipelineState> state(new MeshPipelineState());
    state->output_ = output;
    state->root_signature_ = root_signature;
    state->mesh_shader_ = mesh_shader;
    state->draw_vs_ = draw_desc.vs;
    state->draw_ps_ = draw_desc.ps;
    state->root_signature_id_ = draw_desc.root_signature_id;
    if (!valid_mesh_output_layout(output)) {
        state->diagnostics_ |= BridgeDiag::MissingPipelineLayout;
    }
    {
        bool known_mesh_draw_id = false;
        {
            std::shared_lock lock(resources_mutex_);
            known_mesh_draw_id = mesh_draw_vs_specs_.count(draw_desc.vs) != 0;
        }
        if (!known_mesh_draw_id) {
            std::unique_lock lock(resources_mutex_);
            mesh_draw_vs_specs_.try_emplace(draw_desc.vs,
                                            MeshDrawVsSpec{output.max_vertices, output.max_primitives,
                                                           output.vertex_words, false, {}});
        }
    }

    // Validate stage (compute) and draw (graphics) modules/layouts synchronously so callers get
    // exact diagnostics immediately without eagerly allocating GraphicsPso/ComputePipelineState
    // or BindGroupPlan storage for never-drawn mesh PSOs.
    bool stage_known = true;
    state->stage_cs_module_id_ = module_id(mesh_shader, &stage_known);
    if (!stage_known || state->stage_cs_module_id_ == 0) {
        state->stage_diagnostics_ |= BridgeDiag::UnknownShaderModule;
    }
    state->stage_base_layout_ = find_layout(mesh_shader, 0);
    if (state->stage_base_layout_ == nullptr) {
        state->stage_diagnostics_ |= BridgeDiag::MissingPipelineLayout;
    } else {
        if (root_signature == nullptr) {
            state->stage_diagnostics_ |= BridgeDiag::BindGroupBuildFailed;
        }
        const bool g3_rt = state->stage_base_layout_->groups.size() > kMeshOutputGroup &&
                           state->stage_base_layout_->groups[kMeshOutputGroup] != nullptr &&
                           state->stage_base_layout_->groups[kMeshOutputGroup]->runtime_owned;
        if (!is_valid_mesh_base_group_count(state->stage_base_layout_->groups.size(), kMeshOutputGroup, g3_rt)) {
            state->stage_diagnostics_ |= BridgeDiag::MissingPipelineLayout;
            state->stage_base_layout_ = nullptr;
        }
    }

    bool vs_known = true;
    bool ps_known = true;
    state->draw_vs_module_id_ = module_id(draw_desc.vs, &vs_known);
    state->draw_fs_module_id_ = module_id(draw_desc.ps, &ps_known);
    if (!vs_known || !ps_known) {
        state->draw_diagnostics_ |= BridgeDiag::UnknownShaderModule;
    }
    state->draw_base_layout_ = find_layout(draw_desc.vs, draw_desc.ps);
    if (state->draw_base_layout_ == nullptr) {
        state->draw_diagnostics_ |= BridgeDiag::MissingPipelineLayout;
    } else {
        if (root_signature == nullptr) {
            state->draw_diagnostics_ |= BridgeDiag::BindGroupBuildFailed;
        }
        const bool g3_rt = state->draw_base_layout_->groups.size() > kMeshOutputGroup &&
                           state->draw_base_layout_->groups[kMeshOutputGroup] != nullptr &&
                           state->draw_base_layout_->groups[kMeshOutputGroup]->runtime_owned;
        if (!is_valid_mesh_base_group_count(state->draw_base_layout_->groups.size(), kMeshOutputGroup, g3_rt)) {
            state->draw_diagnostics_ |= BridgeDiag::MissingPipelineLayout;
            state->draw_base_layout_ = nullptr;
        }
    }
    state->diagnostics_ |= state->stage_diagnostics_ | state->draw_diagnostics_;

    pso::D3D12GraphicsPsoDesc sanitized = draw_desc;
    sanitized.RasterizerState.SlopeScaledDepthBias =
        sanitize_depth_bias_float(draw_desc.RasterizerState.SlopeScaledDepthBias);
    sanitized.RasterizerState.DepthBiasClamp = sanitize_depth_bias_float(draw_desc.RasterizerState.DepthBiasClamp);

    // Rare fallback: if a caller supplies caller-owned pointer arrays (never true for standard
    // mesh pipelines, which have no input layout), materialize immediately while pointers are live.
    if (draw_desc.NumInputElements != 0 || draw_desc.vs_input_signature_count != 0 ||
        draw_desc.vs_input_fetch_count != 0) {
        pso::PipelineKeyOptions key_options;
        key_options.features = options_.features;
        key_options.max_color_attachment_bytes_per_sample = options_.max_color_attachment_bytes_per_sample;
        std::unique_ptr<ComputePipelineState> stage(new ComputePipelineState());
        pso::D3D12ComputePsoDesc stage_desc{};
        stage_desc.cs = mesh_shader;
        stage_desc.root_signature_id = draw_desc.root_signature_id;
        stage->key_ = pso::make_compute_pipeline_key(stage_desc);
        stage->root_signature_ = root_signature;
        stage->cs_module_id_ = state->stage_cs_module_id_;
        stage->diagnostics_ = state->stage_diagnostics_;
        if (state->stage_base_layout_ != nullptr) {
            stage->layout_ = mesh_layout(state->stage_base_layout_, GpuShaderStageBits::Compute,
                                         static_cast<uint8_t>(GpuBufferBindingType::Storage));
            if (stage->layout_ != nullptr && root_signature != nullptr) {
                stage->plans_ = intern_bind_group_plans(*root_signature, stage->layout_, d3d::WebGpuStage::Compute);
                stage->ro_pack_plan_ = build_ro_pack_plan(*root_signature, stage->layout_, d3d::WebGpuStage::Compute);
                stage->st_spill_plan_ =
                    build_st_spill_plan(*root_signature, stage->layout_, d3d::WebGpuStage::Compute);
            }
        }
        if (stage->cs_module_id_ != 0) {
            stage->pipeline_id_ = pipeline_cache_->acquire(stage->key_).pipeline_id;
        }

        std::unique_ptr<GraphicsPipelineState> draw(new GraphicsPipelineState(sanitized, key_options));
        draw->root_signature_ = root_signature;
        draw->vs_module_id_ = state->draw_vs_module_id_;
        draw->fs_module_id_ = state->draw_fs_module_id_;
        draw->diagnostics_ = state->draw_diagnostics_;
        if (state->draw_base_layout_ != nullptr) {
            draw->layout_ = mesh_layout(state->draw_base_layout_, GpuShaderStageBits::Vertex,
                                        static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
            if (draw->layout_ != nullptr && root_signature != nullptr) {
                draw->plans_ = intern_bind_group_plans(*root_signature, draw->layout_,
                                                       d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
                draw->ro_pack_plan_ = build_ro_pack_plan(*root_signature, draw->layout_,
                                                         d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
            }
        }
        state->stage_ = std::move(stage);
        state->draw_ = std::move(draw);
        state->materialized_.store(true, std::memory_order_release);
        return state;
    }

    state->draw_state_ = intern_mesh_draw_state(sanitized);
    return state;
}

void StateBridgeDevice::release_mesh_pipeline_state(std::unique_ptr<MeshPipelineState> state, CommandEncoder& encoder) {
    if (state != nullptr && state->draw_ != nullptr) {
        release_pipeline_state(std::move(state->draw_), encoder);
    }
}

StateBridgeDevice::IndirectClamp StateBridgeDevice::indirect_clamp(CommandEncoder& encoder, uint32_t kind) {
    std::lock_guard lock(objects_mutex_);
    IndirectClamp& c = indirect_clamp_;
    const uint32_t k = std::min<uint32_t>(kind, kIndirectClampKinds - 1u);
    if (c.group_layout == 0) {
        GpuBindGroupLayoutEntry entries[5] = {};
        const uint8_t types[5] = {static_cast<uint8_t>(GpuBufferBindingType::Uniform),
                                  static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage),
                                  static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage),
                                  static_cast<uint8_t>(GpuBufferBindingType::Storage),
                                  static_cast<uint8_t>(GpuBufferBindingType::Storage)};
        for (uint32_t i = 0; i < 5; ++i) {
            entries[i].binding = i;
            entries[i].visibility = GpuShaderStageBits::Compute;
            entries[i].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            entries[i].binding_type = types[i];
        }
        entries[0].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;  // params slot in the root constant ring
        entries[0].min_binding_size = 32;
        entries[3].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;  // output window in the indirect ring
        c.group_layout = allocate_id();
        emit_device_object(c.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.group_layout;
            layout.entry_count = 5;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
    }
    // Every kind at once: a pipeline created mid-run would keep a later clamp out of its batch slot.
    for (uint32_t& pipeline : indirect_clamp_pipelines_) {
        if (pipeline != 0) {
            continue;
        }
        const uint32_t pk = static_cast<uint32_t>(&pipeline - indirect_clamp_pipelines_);
        pipeline = allocate_id();
        emit_device_object(pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute, indirect_clamp_wgsl_for_kind(pk));
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload cp{};
            cp.id = pipeline;
            cp.cs_module_id = module;
            cp.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
        });
    }
    c.pipeline = indirect_clamp_pipelines_[k];
    if (c.ring == 0) {
        c.ring = allocate_id();
        emit_device_object(c.ring, encoder, [&](CommandEncoder& dst) {
            dst.create_buffer(c.ring, GpuBufferUsage::Storage | GpuBufferUsage::Indirect,
                              kIndirectRingBytes + kIndirectWindowBytes);
        });
    }
    if (c.stats == 0) {
        c.stats = allocate_id();
        emit_device_object(c.stats, encoder, [&](CommandEncoder& dst) {
            dst.create_buffer(c.stats, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc,
                              indirect_split::kStatsBufferBytes);
        });
    }
    return c;
}

uint32_t StateBridgeDevice::indirect_clamp_group(const IndirectClamp& clamp, uint32_t params_ring, uint32_t args,
                                                 uint32_t count, CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        const ResourcePairKey key{args, count};
        BoundedGroupEntry& slot = indirect_groups_[key];
        if (slot.id == 0) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[5] = {};
            const uint32_t ids[5] = {params_ring, args, count != 0 ? count : args, clamp.ring, clamp.stats};
            const uint64_t sizes[5] = {32, 0, 0, kIndirectWindowBytes, indirect_split::kStatsBufferBytes};
            for (uint32_t i = 0; i < 5; ++i) {
                e[i].binding = i;
                e[i].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
                e[i].resource_id = ids[i];
                e[i].size = sizes[i];
            }
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = clamp.group_layout;
            g.entry_count = 5;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        }
        id = slot.id;
        touch_bounded_group_lru(indirect_groups_, indirect_group_lru_, indirect_group_tick_, key,
                                kMaxIndirectBindGroups, &evicted);
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_resource(old_id);
    }
    return id;
}

StateBridgeDevice::IndirectConstants StateBridgeDevice::indirect_constants(CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    IndirectConstants& c = indirect_constants_;
    if (c.pipeline == 0) {
        GpuBindGroupLayoutEntry entries[3] = {};
        const uint8_t types[3] = {static_cast<uint8_t>(GpuBufferBindingType::Storage),
                                  static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage),
                                  static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage)};
        for (uint32_t i = 0; i < 3; ++i) {
            entries[i].binding = i;
            entries[i].visibility = GpuShaderStageBits::Compute;
            entries[i].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            entries[i].binding_type = types[i];
        }
        entries[0].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;  // the chunk in the root-constant ring
        c.group_layout = allocate_id();
        emit_device_object(c.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.group_layout;
            layout.entry_count = 3;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        c.pipeline = allocate_id();
        emit_device_object(c.pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute, indirect_constants_wgsl());
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload cp{};
            cp.id = c.pipeline;
            cp.cs_module_id = module;
            cp.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
        });
    }
    return c;
}

uint32_t StateBridgeDevice::indirect_constants_group(const IndirectConstants& pass, uint32_t ring, uint32_t args,
                                                     uint32_t count, uint32_t window_bytes, CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        const IndirectConstantsKey key{args, count, window_bytes};
        BoundedGroupEntry& slot = indirect_constants_groups_[key];
        if (slot.id == 0) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[3] = {};
            const uint32_t ids[3] = {ring, args, count != 0 ? count : args};
            const uint64_t sizes[3] = {window_bytes, 0, 0};
            for (uint32_t i = 0; i < 3; ++i) {
                e[i].binding = i;
                e[i].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
                e[i].resource_id = ids[i];
                e[i].size = sizes[i];
            }
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = pass.group_layout;
            g.entry_count = 3;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        }
        id = slot.id;
        touch_bounded_group_lru(indirect_constants_groups_, indirect_constants_lru_, indirect_constants_tick_, key,
                                kMaxIndirectBindGroups, &evicted);
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_resource(old_id);
    }
    return id;
}

bool StateBridgeDevice::indirect_clamp_group_known(uint32_t args, uint32_t count) {
    std::lock_guard lock(objects_mutex_);
    const auto it = indirect_groups_.find(ResourcePairKey{args, count});
    return it != indirect_groups_.end() && it->second.id != 0;
}

uint32_t StateBridgeDevice::allocate_indirect_window() {
    std::lock_guard lock(objects_mutex_);
    // GPU-ordered: the clamp pass that overwrites a reused window runs after the work that read it.
    if (indirect_cursor_ + kIndirectWindowBytes > kIndirectRingBytes) {
        indirect_cursor_ = 0;
    }
    const uint32_t offset = indirect_cursor_;
    indirect_cursor_ += (kIndirectWindowBytes + 255u) & ~255u;
    return offset;
}

ro_pack::PoolStats StateBridgeDevice::ro_pack_pool_stats() const {
    std::lock_guard lock(objects_mutex_);
    return ro_pack_pool_.stats();
}

StateBridgeDevice::RoPackCopyPipeline StateBridgeDevice::ro_pack_copy_pipeline(CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    RoPackCopyPipeline& c = ro_pack_copy_;
    if (c.pipeline == 0) {
        GpuBindGroupLayoutEntry entries[3] = {};
        const uint8_t types[3] = {static_cast<uint8_t>(GpuBufferBindingType::Uniform),
                                  static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage),
                                  static_cast<uint8_t>(GpuBufferBindingType::Storage)};
        for (uint32_t i = 0; i < 3; ++i) {
            entries[i].binding = i;
            entries[i].visibility = GpuShaderStageBits::Compute;
            entries[i].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            entries[i].binding_type = types[i];
        }
        entries[0].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
        entries[0].min_binding_size = sizeof(ro_pack::CopyPassParams);
        c.group_layout = allocate_id();
        emit_device_object(c.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.group_layout;
            layout.entry_count = 3;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        c.pipeline = allocate_id();
        emit_device_object(c.pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute, ro_pack::copy_shader_wgsl());
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload cp{};
            cp.id = c.pipeline;
            cp.cs_module_id = module;
            cp.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
        });
    }
    return c;
}

uint32_t StateBridgeDevice::ro_pack_copy_group(const RoPackCopyPipeline& pass, uint32_t params_ring,
                                               uint32_t src_buffer, uint32_t dst_buffer, CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        const ResourcePairKey key{src_buffer, dst_buffer};
        BoundedGroupEntry& slot = ro_pack_copy_groups_[key];
        if (slot.id == 0) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[3] = {};
            const uint32_t ids[3] = {params_ring, src_buffer, dst_buffer};
            const uint64_t sizes[3] = {sizeof(ro_pack::CopyPassParams), 0u, 0u};
            for (uint32_t i = 0; i < 3; ++i) {
                e[i].binding = i;
                e[i].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
                e[i].resource_id = ids[i];
                e[i].size = sizes[i];
            }
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = pass.group_layout;
            g.entry_count = 3;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        }
        id = slot.id;
        touch_bounded_group_lru(ro_pack_copy_groups_, ro_pack_copy_group_lru_, ro_pack_copy_group_tick_, key,
                                ro_pack::kMaxCopyBindGroups, &evicted);
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_unrecorded(old_id);  // possibly bound by a list still recording
    }
    return id;
}

ro_pack::Slice StateBridgeDevice::ro_pack_allocate_slice(uint64_t required_bytes, CommandEncoder& encoder,
                                                         bool* out_wrapped) {
    ro_pack::Slice slice{};
    std::vector<uint32_t> retired_buffers;
    std::vector<uint32_t> stale_bgs;
    {
        std::lock_guard lock(objects_mutex_);
        slice = ro_pack_pool_.allocate_slice(
            required_bytes,
            [this]() { return allocate_id(); },
            [this, &encoder](uint32_t id, uint64_t byte_size) {
                emit_device_object(id, encoder, [&](CommandEncoder& dst) {
                    dst.create_buffer(id, GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, byte_size);
                });
            },
            &retired_buffers, out_wrapped);
        if (!retired_buffers.empty()) {
            for (const uint32_t buf_id : retired_buffers) {
                for (auto it = ro_pack_copy_groups_.begin(); it != ro_pack_copy_groups_.end();) {
                    if (it->first.first == buf_id || it->first.second == buf_id) {
                        stale_bgs.push_back(it->second.id);
                        it = ro_pack_copy_groups_.erase(it);
                    } else {
                        ++it;
                    }
                }
                runtime_group3_cache_.erase_if(
                    [buf_id](const RuntimeGroup3BindGroupKey& k) {
                        return k.ro_buffer_id == buf_id || k.st_buffer_id == buf_id;
                    },
                    &stale_bgs);
            }
        }
    }
    for (const uint32_t bg_id : stale_bgs) {
        defer_destroy_resource(bg_id);
    }
    for (const uint32_t buf_id : retired_buffers) {
        defer_destroy_resource(buf_id);
    }
    return slice;
}

uint32_t StateBridgeDevice::ensure_mesh_output_buffer(CommandEncoder& encoder) {
    if (const uint32_t cached = mesh_output_buffer_cached_.load(std::memory_order_acquire); cached != 0u) [[likely]] {
        return cached;
    }
    std::lock_guard lock(objects_mutex_);
    if (mesh_output_buffer_ == 0u) {
        mesh_output_buffer_ = allocate_id();
        emit_device_object(mesh_output_buffer_, encoder, [&](CommandEncoder& dst) {
            dst.create_buffer(mesh_output_buffer_, GpuBufferUsage::Storage, kMeshOutputBytes);
        });
    }
    mesh_output_buffer_cached_.store(mesh_output_buffer_, std::memory_order_release);
    return mesh_output_buffer_;
}

uint32_t StateBridgeDevice::runtime_group3_bind_group(const GroupLayoutRecord& group, const ro_pack::Slice* ro_slice,
                                                      const st_spill::Slice* st_slice, CommandEncoder& encoder,
                                                      const dyn_heap::Bindings* dyn, bool include_mesh_output,
                                                      const ro_pack_direct::Bindings* ro_direct,
                                                      RuntimeGroup3MruSlot* mru) {
    const bool has_ro = ro_slice != nullptr && ro_slice->valid();
    const bool has_st = st_slice != nullptr && st_slice->valid();
    const bool has_dyn = dyn != nullptr && dyn->valid();
    if (!has_ro && !has_st && !has_dyn && !include_mesh_output) {
        return 0;
    }
    if (include_mesh_output && !has_ro && !has_st && !has_dyn) {
        return mesh_output_group(group, encoder);
    }
    const RuntimeGroup3BindGroupKey key{
        group.id,
        has_ro ? ro_slice->buffer_id : 0u,
        has_ro ? ro_slice->byte_offset : 0ull,
        has_ro ? ro_slice->byte_size : 0ull,
        has_st ? st_slice->buffer_id : 0u,
        has_st ? st_slice->byte_offset : 0ull,
        has_st ? st_slice->byte_size : 0ull,
        false,
        has_dyn ? dyn->meta : 0u, has_dyn ? dyn->arena : 0u, has_dyn ? dyn->ctx : 0u, has_dyn ? dyn->arena1 : 0u, has_dyn ? dyn->arena2 : 0u, has_dyn ? dyn->arena3 : 0u, include_mesh_output, has_ro && ro_direct != nullptr ? *ro_direct : ro_pack_direct::Bindings{},
    };
    if (mru != nullptr) {
        if (const uint32_t mru_id = mru->lookup(runtime_group3_cache_.epoch(), key); mru_id != 0u) [[likely]] {
            return mru_id;
        }
    }
    if (const auto hit = runtime_group3_cache_.find_and_touch(key); hit.id != 0u) [[likely]] {
        if (mru != nullptr) {
            mru->store(key, hit.id, hit.epoch);
        }
        return hit.id;
    }
    const uint32_t mesh_buf = include_mesh_output ? ensure_mesh_output_buffer(encoder) : 0u;
    const uint32_t candidate_id = allocate_id();
    GpuBindGroupEntry2 e[10 + ro_pack_direct::kMaxDirect]{};
    const uint32_t count = fill_runtime_group3_entries(
        key, mesh_buf, nullptr, has_dyn ? dyn->meta_bytes : 0u, has_dyn ? dyn->arena_bytes : 0u,
        has_dyn ? dyn->arena1_bytes : 0u, e, has_dyn ? dyn->arena2_bytes : 0u, has_dyn ? dyn->arena3_bytes : 0u);
    GpuCreateBindGroup2Payload g{candidate_id, group.id, count, 0u};
    emit_device_object(candidate_id, encoder, [&](CommandEncoder& dst) {
        dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e,
                        static_cast<uint32_t>(count * sizeof(GpuBindGroupEntry2)));
    });
    std::vector<uint32_t> evicted;
    const auto pub = runtime_group3_cache_.publish_or_get(key, candidate_id, &evicted);
    if (!pub.inserted) {
        defer_destroy_resource(candidate_id);
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_unrecorded(old_id);  // possibly bound by a list still recording
    }
    if (mru != nullptr && pub.id != 0u) {
        mru->store(key, pub.id, pub.epoch);
    }
    return pub.id;
}

StateBridgeDevice::SharedRoPackPlan StateBridgeDevice::build_ro_pack_plan(const d3d::RootSignature& root_signature,
                                                                          const PipelineLayoutRecord* layout,
                                                                          uint32_t pipeline_stages) {
    if (layout == nullptr || !layout->ro_pack || layout->ro_pack_entries.empty()) {
        return {};
    }
    std::vector<d3d::ShaderBinding> joins;
    joins.reserve(layout->ro_pack_entries.size());
    for (size_t i = 0; i < layout->ro_pack_entries.size(); ++i) {
        d3d::ShaderBinding j = layout->ro_pack_entries[i].join;
        j.binding = static_cast<uint32_t>(i);
        joins.push_back(j);
    }
    return std::make_shared<const d3d::BindGroupPlan>(
        d3d::BindGroupPlan::build(root_signature, joins, pipeline_stages));
}

st_spill::PoolStats StateBridgeDevice::st_spill_pool_stats() const {
    std::lock_guard lock(objects_mutex_);
    return st_spill_pool_.stats();
}

StateBridgeDevice::StSpillPipeline StateBridgeDevice::st_spill_clear_pipeline(CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    StSpillPipeline& c = st_spill_clear_;
    if (c.pipeline == 0) {
        GpuBindGroupLayoutEntry entries[2] = {};
        entries[0].binding = 0;
        entries[0].visibility = GpuShaderStageBits::Compute;
        entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entries[0].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        entries[0].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
        entries[0].min_binding_size = sizeof(st_spill::ClearPassParams);
        entries[1].binding = 1;
        entries[1].visibility = GpuShaderStageBits::Compute;
        entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entries[1].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
        c.group_layout = allocate_id();
        emit_device_object(c.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.group_layout;
            layout.entry_count = 2;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        c.pipeline = allocate_id();
        emit_device_object(c.pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute, st_spill::clear_dirty_shader_wgsl());
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload cp{};
            cp.id = c.pipeline;
            cp.cs_module_id = module;
            cp.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
        });
    }
    return c;
}

uint32_t StateBridgeDevice::st_spill_clear_group(const StSpillPipeline& pass, uint32_t params_ring,
                                                 uint32_t spill_buffer, CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        BoundedGroupEntry& slot = st_spill_clear_groups_[spill_buffer];
        if (slot.id == 0) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[2] = {};
            e[0].binding = 0;
            e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            e[0].resource_id = params_ring;
            e[0].size = sizeof(st_spill::ClearPassParams);
            e[1].binding = 1;
            e[1].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            e[1].resource_id = spill_buffer;
            e[1].size = 0u;
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = pass.group_layout;
            g.entry_count = 2;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        }
        id = slot.id;
        touch_bounded_group_lru(st_spill_clear_groups_, st_spill_clear_group_lru_, st_spill_clear_group_tick_,
                                spill_buffer, st_spill::kMaxClearBindGroups, &evicted);
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_resource(old_id);
    }
    return id;
}

StateBridgeDevice::StSpillPipeline StateBridgeDevice::st_spill_scatter_pipeline(uint8_t dst_storage_format,
                                                                                uint8_t view_dimension,
                                                                                CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    const uint32_t key = (uint32_t{dst_storage_format} << 8) | view_dimension;
    StSpillPipeline& c = st_spill_scatter_pipelines_[key];
    if (c.pipeline == 0) {
        GpuBindGroupLayoutEntry entries[3] = {};
        entries[0].binding = 0;
        entries[0].visibility = GpuShaderStageBits::Compute;
        entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entries[0].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        entries[0].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
        entries[0].min_binding_size = sizeof(st_spill::ScatterPassParams);
        entries[1].binding = 1;
        entries[1].visibility = GpuShaderStageBits::Compute;
        entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entries[1].binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        entries[2].binding = 2;
        entries[2].visibility = GpuShaderStageBits::Compute;
        entries[2].type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        entries[2].binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        entries[2].view_dimension = view_dimension;
        entries[2].storage_format = dst_storage_format;
        c.group_layout = allocate_id();
        emit_device_object(c.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = c.group_layout;
            layout.entry_count = 3;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        c.pipeline = allocate_id();
        emit_device_object(c.pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute,
                                     st_spill::scatter_shader_wgsl(dst_storage_format, view_dimension));
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload cp{};
            cp.id = c.pipeline;
            cp.cs_module_id = module;
            cp.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
        });
    }
    return c;
}

uint32_t StateBridgeDevice::st_spill_scatter_group(const StSpillPipeline& pass, uint32_t params_ring,
                                                   uint32_t spill_buffer, uint32_t dst_texture, uint8_t dst_format,
                                                   uint8_t view_dimension, uint32_t mip, uint32_t base_layer,
                                                   CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        const StSpillScatterGroupKey key{
            pass.group_layout, spill_buffer, dst_texture, mip, base_layer, dst_format, view_dimension, {},
        };
        BoundedGroupEntry& slot = st_spill_scatter_groups_[key];
        if (slot.id == 0) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[3] = {};
            e[0].binding = 0;
            e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            e[0].resource_id = params_ring;
            e[0].size = sizeof(st_spill::ScatterPassParams);
            e[1].binding = 1;
            e[1].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            e[1].resource_id = spill_buffer;
            e[1].size = 0u;
            e[2].binding = 2;
            e[2].resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
            e[2].resource_id = dst_texture;
            e[2].view.format = dst_format;
            e[2].view.dimension = view_dimension;
            e[2].view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
            e[2].view.base_mip_level = static_cast<uint16_t>(mip);
            e[2].view.mip_level_count = 1;
            e[2].view.base_array_layer = base_layer;
            e[2].view.array_layer_count = 1;
            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = pass.group_layout;
            g.entry_count = 3;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        }
        id = slot.id;
        touch_bounded_group_lru(st_spill_scatter_groups_, st_spill_scatter_group_lru_, st_spill_scatter_group_tick_,
                                key, st_spill::kMaxScatterBindGroups, &evicted);
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_resource(old_id);
    }
    return id;
}

st_spill::Slice StateBridgeDevice::st_spill_allocate_slice(uint64_t required_bytes, CommandEncoder& encoder,
                                                           bool* out_wrapped) {
    st_spill::Slice slice{};
    std::vector<uint32_t> retired_buffers;
    std::vector<uint32_t> stale_bgs;
    {
        std::lock_guard lock(objects_mutex_);
        slice = st_spill_pool_.allocate_slice(
            required_bytes,
            [this]() { return allocate_id(); },
            [this, &encoder](uint32_t id, uint64_t byte_size) {
                emit_device_object(id, encoder, [&](CommandEncoder& dst) {
                    dst.create_buffer(id, GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, byte_size);
                });
            },
            &retired_buffers, out_wrapped);
        if (!retired_buffers.empty()) {
            for (const uint32_t buf_id : retired_buffers) {
                for (auto it = ro_pack_copy_groups_.begin(); it != ro_pack_copy_groups_.end();) {
                    if (it->first.first == buf_id || it->first.second == buf_id) {
                        stale_bgs.push_back(it->second.id);
                        it = ro_pack_copy_groups_.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = st_spill_clear_groups_.begin(); it != st_spill_clear_groups_.end();) {
                    if (it->first == buf_id) {
                        stale_bgs.push_back(it->second.id);
                        it = st_spill_clear_groups_.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = st_spill_scatter_groups_.begin(); it != st_spill_scatter_groups_.end();) {
                    if (it->first.spill_buffer == buf_id) {
                        stale_bgs.push_back(it->second.id);
                        it = st_spill_scatter_groups_.erase(it);
                    } else {
                        ++it;
                    }
                }
                runtime_group3_cache_.erase_if(
                    [buf_id](const RuntimeGroup3BindGroupKey& k) {
                        return k.ro_buffer_id == buf_id || k.st_buffer_id == buf_id;
                    },
                    &stale_bgs);
            }
        }
    }
    for (const uint32_t bg_id : stale_bgs) {
        defer_destroy_resource(bg_id);
    }
    for (const uint32_t buf_id : retired_buffers) {
        defer_destroy_resource(buf_id);
    }
    return slice;
}

StateBridgeDevice::SharedStSpillPlan StateBridgeDevice::build_st_spill_plan(const d3d::RootSignature& root_signature,
                                                                            const PipelineLayoutRecord* layout,
                                                                            uint32_t pipeline_stages) {
    if (layout == nullptr || !layout->st_spill || layout->st_spill_entries.empty()) {
        return {};
    }
    std::vector<d3d::ShaderBinding> joins;
    joins.reserve(layout->st_spill_entries.size());
    for (size_t i = 0; i < layout->st_spill_entries.size(); ++i) {
        d3d::ShaderBinding j = layout->st_spill_entries[i].join;
        j.binding = static_cast<uint32_t>(i);
        joins.push_back(j);
    }
    return std::make_shared<const d3d::BindGroupPlan>(
        d3d::BindGroupPlan::build(root_signature, joins, pipeline_stages));
}

StateBridgeDevice::ViewKey StateBridgeDevice::make_view_key(const ViewRecord& record) noexcept {
    ViewKey key{};
    key.texture_id = record.texture_id;
    key.resource_id = record.resource_id;
    key.view = record.view;
    key.view.reserved = 0;
    key.range = record.range;
    key.usage = static_cast<uint8_t>(record.usage);
    return key;
}

static pso::WgpuTextureFormat host_texture_format(const TextureInfo& tex, uint32_t features) noexcept {
    if (tex.created_format != pso::WgpuTextureFormat::Undefined) {
        return tex.created_format;
    }
    const pso::FormatUsage usage = tex.depth_stencil  ? pso::FormatUsage::DepthStencil
                                   : tex.render_target ? pso::FormatUsage::RenderTarget
                                   : tex.sampled_only  ? pso::FormatUsage::SampledOnly
                                                       : pso::FormatUsage::Sampled;
    return pso::map_texture_format(tex.format, usage, features).format;
}

bool StateBridgeDevice::is_depth_texture_tracked(uint32_t resource_id) const {
    if (resource_id == 0 || depth_textures_count_.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard lock(views_mutex_);
    return depth_textures_.count(resource_id) != 0;
}

bool StateBridgeDevice::is_depth_resource(uint32_t resource_id) const {
    if (resource_id == 0) {
        return false;
    }
    {
        std::shared_lock lock(resources_mutex_);
        if (const auto it = textures_.find(resource_id); it != textures_.end() && it->second.depth_stencil) {
            return true;
        }
    }
    return is_depth_texture_tracked(resource_id);
}

uint32_t StateBridgeDevice::intern_view(const ViewRecord& record, bool mark_depth_texture) const {
    const ViewKey key = make_view_key(record);
    std::lock_guard lock(views_mutex_);
    if (mark_depth_texture && record.resource_id != 0) {
        if (depth_textures_.insert(record.resource_id).second) {
            depth_textures_count_.store(depth_textures_.size(), std::memory_order_release);
        }
    }
    if (const auto it = view_ids_.find(key); it != view_ids_.end()) {
        return it->second;
    }
    uint32_t id = 0;
    if (!free_views_.empty()) {
        id = free_views_.back();
        free_views_.pop_back();
        prune_state_.free_view_count.store(free_views_.size(), std::memory_order_relaxed);
        views_[id - 1] = record;
    } else {
        views_.push_back(record);
        view_live_.push_back(0);
        id = static_cast<uint32_t>(views_.size());
    }
    view_live_[id - 1] = 1;
    view_ids_.emplace(key, id);
    views_by_texture_[record.texture_id].push_back(id);
    if (record.resource_id != 0 && record.resource_id != record.texture_id) {
        views_by_texture_[record.resource_id].push_back(id);
    }
    adjust_gauge(g_live_views, views_tracked_, view_ids_.size());
    return id;
}

std::vector<uint32_t> StateBridgeDevice::retire_views(uint32_t texture_id) {
    std::lock_guard lock(views_mutex_);
    if (depth_textures_.erase(texture_id) != 0) {
        depth_textures_count_.store(depth_textures_.size(), std::memory_order_release);
    }
    std::vector<uint32_t> retired;
    const auto it = views_by_texture_.find(texture_id);
    if (it == views_by_texture_.end()) {
        return retired;
    }
    const std::vector<uint32_t> ids = std::move(it->second);
    views_by_texture_.erase(it);
    retired.reserve(ids.size());
    for (const uint32_t id : ids) {
        if (id == 0 || id > view_live_.size() || view_live_[id - 1] == 0) {
            continue;  // already retired through its other texture id
        }
        view_ids_.erase(make_view_key(views_[id - 1]));
        view_live_[id - 1] = 0;
        views_[id - 1] = ViewRecord{};
        free_views_.push_back(id);
        retired.push_back(id);
    }
    prune_state_.free_view_count.store(free_views_.size(), std::memory_order_relaxed);
    adjust_gauge(g_live_views, views_tracked_, view_ids_.size());
    return retired;
}

size_t StateBridgeDevice::live_view_count() const {
    std::lock_guard lock(views_mutex_);
    return view_ids_.size();
}

const ViewRecord* StateBridgeDevice::view(uint32_t view_id) const {
    std::lock_guard lock(views_mutex_);
    if (view_id == 0 || view_id > views_.size() || view_live_[view_id - 1] == 0) {
        return nullptr;
    }
    return &views_[view_id - 1];
}

bool StateBridgeDevice::resolve_view_descriptor(uint64_t cpu_handle, d3d::DescriptorKind kind,
                                                d3d::ViewDescriptor* out) const {
    d3d::ResolvedDescriptor resolved{};
    if (heaps_.resolve_cpu(d3d::CpuDescriptorHandle{cpu_handle}, &resolved) != d3d::Status::Ok ||
        resolved.heap == nullptr) {
        return false;
    }
    const d3d::ViewDescriptor* v = resolved.heap->view(resolved.index);
    if (v == nullptr || v->kind != kind) {
        return false;
    }
    *out = *v;
    return true;
}

uint64_t StateBridgeDevice::rtv_descriptor_increment() const {
    return d3d::descriptor_handle_increment_size(d3d::DescriptorHeapType::Rtv);
}

bool StateBridgeDevice::resolve_rtv(uint64_t cpu_handle, pso::RenderTargetViewInfo* out) const {
    return resolve_rtv_with_resource(cpu_handle, out, nullptr);
}

bool StateBridgeDevice::resolve_rtv_with_resource(uint64_t cpu_handle, pso::RenderTargetViewInfo* out,
                                                  uint32_t* out_resource_id) const {
    if (out_resource_id != nullptr) {
        *out_resource_id = 0;
    }
    d3d::ViewDescriptor v{};
    if (!resolve_view_descriptor(cpu_handle, d3d::DescriptorKind::Rtv, &v)) {
        return false;
    }
    if (out_resource_id != nullptr) {
        *out_resource_id = v.resource_id;
    }
    *out = pso::RenderTargetViewInfo{};
    if (v.resource_id == 0) {
        return true;  // null descriptor: unbound slot
    }
    TextureInfo tex{};
    if (!texture_info(v.resource_id, &tex)) {
        return false;
    }
    const pso::DxgiFormat format = v.format != 0 ? to_dxgi(v.format) : tex.format;
    const uint32_t mip = v.first_mip;
    uint32_t layer = 0;
    switch (v.dimension) {
    case d3d::ViewDimension::Texture1DArray:
    case d3d::ViewDimension::Texture2DArray:
    case d3d::ViewDimension::Texture2DMsArray:
        layer = v.first_array_slice;
        break;
    default:
        break;
    }
    const pso::WgpuTextureFormat tex_wgpu =
        tex.created_format != pso::WgpuTextureFormat::Undefined
            ? tex.created_format
            : pso::map_texture_format(tex.format, pso::FormatUsage::RenderTarget, options_.features).format;
    pso::WgpuTextureFormat view_wgpu =
        pso::map_texture_format(format, pso::FormatUsage::RenderTarget, options_.features).format;
    pso::DxgiFormat resolved_dxgi = format;
    if (tex.format == pso::DxgiFormat::A8_UNORM) {
        // A8_UNORM is held as rgba8unorm with (0, 0, 0, a): keep A8_UNORM identity so
        // pipeline specialization and clears preserve the alpha-only write mask and zero RGB.
        view_wgpu = tex_wgpu;
        resolved_dxgi = pso::DxgiFormat::A8_UNORM;
    } else if (tex_wgpu != pso::WgpuTextureFormat::Undefined && view_wgpu != pso::WgpuTextureFormat::Undefined &&
               !is_compatible_view_format(tex_wgpu, view_wgpu)) {
        view_wgpu = tex_wgpu;
        resolved_dxgi = tex.format;
    }
    ViewRecord record{};
    record.resource_id = v.resource_id;
    record.texture_id = tex.swapchain ? kGpuSwapchainTextureId : v.resource_id;
    record.view.format = static_cast<uint8_t>(view_wgpu);
    record.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    record.view.base_mip_level = static_cast<uint16_t>(mip);
    record.view.mip_level_count = 1;
    record.view.base_array_layer = layer;
    record.view.array_layer_count = 1;
    record.range = d3d::SubresourceRange{mip, 1, layer, 1, 0, d3d::kAllMips};
    record.usage = d3d::ResourceUsage::RenderTarget;
    out->view_id = intern_view(record);
    out->format = resolved_dxgi;
    out->width = mip_extent(tex.width, mip);
    out->height = mip_extent(tex.height, mip);
    out->sample_count = tex.sample_count;
    out->resource_id = v.resource_id;
    return true;
}

bool StateBridgeDevice::resolve_dsv(uint64_t cpu_handle, pso::DepthStencilViewInfo* out) const {
    return resolve_dsv_with_resource(cpu_handle, out, nullptr);
}

bool StateBridgeDevice::resolve_dsv_with_resource(uint64_t cpu_handle, pso::DepthStencilViewInfo* out,
                                                  uint32_t* out_resource_id) const {
    if (out_resource_id != nullptr) {
        *out_resource_id = 0;
    }
    d3d::ViewDescriptor v{};
    if (!resolve_view_descriptor(cpu_handle, d3d::DescriptorKind::Dsv, &v)) {
        return false;
    }
    if (out_resource_id != nullptr) {
        *out_resource_id = v.resource_id;
    }
    *out = pso::DepthStencilViewInfo{};
    if (v.resource_id == 0) {
        return true;
    }
    TextureInfo tex{};
    if (!texture_info(v.resource_id, &tex)) {
        return false;
    }
    const pso::DxgiFormat format = v.format != 0 ? to_dxgi(v.format) : tex.format;
    const uint32_t mip = v.first_mip;
    uint32_t layer = 0;
    switch (v.dimension) {
    case d3d::DsvDimension::Texture1DArray:
    case d3d::DsvDimension::Texture2DArray:
    case d3d::DsvDimension::Texture2DMsArray:
        layer = v.first_array_slice;
        break;
    default:
        break;
    }
    const uint32_t flags = v.flags & (d3d::DsvFlags::ReadOnlyDepth | d3d::DsvFlags::ReadOnlyStencil);
    const pso::WgpuTextureFormat wgpu_fmt =
        pso::map_texture_format(format, pso::FormatUsage::DepthStencil, options_.features).format;
    const bool has_depth = pso::has_depth_aspect(wgpu_fmt);
    const bool has_stencil = pso::has_stencil_aspect(wgpu_fmt);
    const bool depth_ro = (flags & d3d::DsvFlags::ReadOnlyDepth) != 0;
    const bool stencil_ro = (flags & d3d::DsvFlags::ReadOnlyStencil) != 0;
    const bool all_ro = (!has_depth || depth_ro) && (!has_stencil || stencil_ro);
    ViewRecord record{};
    record.resource_id = v.resource_id;
    record.texture_id = tex.swapchain ? kGpuSwapchainTextureId : v.resource_id;
    record.view.format = static_cast<uint8_t>(wgpu_fmt);
    record.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    record.view.base_mip_level = static_cast<uint16_t>(mip);
    record.view.mip_level_count = 1;
    record.view.base_array_layer = layer;
    record.view.array_layer_count = 1;
    record.range = d3d::SubresourceRange{mip, 1, layer, 1, 0, d3d::kAllMips};
    record.usage = all_ro ? d3d::ResourceUsage::DepthStencilRead : d3d::ResourceUsage::DepthStencilWrite;
    out->view_id = intern_view(record, /*mark_depth_texture=*/true);
    out->format = format;
    out->width = mip_extent(tex.width, mip);
    out->height = mip_extent(tex.height, mip);
    out->sample_count = tex.sample_count;
    out->flags = flags;
    out->resource_id = v.resource_id;
    return true;
}

bool StateBridgeDevice::resolve_gpu_va(uint64_t gpu_address, d3d::GpuVaResolution* out) const {
    std::shared_lock lock(resources_mutex_);
    auto it = buffers_by_va_.upper_bound(gpu_address);
    if (it == buffers_by_va_.begin()) {
        return false;
    }
    --it;
    const uint64_t base = it->first;
    const auto [resource_id, size] = it->second.back();
    if (gpu_address - base >= size) {
        return false;
    }
    out->resource_id = resource_id;
    out->offset = gpu_address - base;
    out->resource_size = size;
    return true;
}

bool StateBridgeDevice::gpu_va_trampoline(void* user, uint64_t gpu_address, d3d::GpuVaResolution* out) {
    return static_cast<const StateBridgeDevice*>(user)->resolve_gpu_va(gpu_address, out);
}

namespace {

uint32_t group_stage_mask(const std::vector<GpuBindGroupLayoutEntry>& entries, uint32_t pipeline_stages) {
    uint32_t mask = 0;
    for (const GpuBindGroupLayoutEntry& e : entries) {
        mask |= e.visibility;
    }
    mask &= pipeline_stages;
    return mask != 0 ? mask : pipeline_stages;
}

}  // namespace

StateBridgeDevice::SharedBindGroupPlans StateBridgeDevice::intern_bind_group_plans(
    const d3d::RootSignature& root_signature,
    const PipelineLayoutRecord* layout,
    uint32_t pipeline_stages) {
    if (layout == nullptr) {
        return {};
    }
    const BindGroupPlanCacheKey key{
        root_signature.hash(),
        layout,
        pipeline_stages,
        root_signature.desc().flags,
        root_signature.parameter_count(),
        static_cast<uint32_t>(root_signature.layout().slots.size()),
    };
    {
        std::lock_guard lock(plan_cache_->mutex);
        if (const auto it = plan_cache_->entries.find(key); it != plan_cache_->entries.end()) {
            if (auto existing = it->second.lock()) {
                return existing;
            }
        }
    }
    BindGroupPlanVec built;
    built.reserve(layout->groups.size());
    const bool is_compute = (pipeline_stages == d3d::WebGpuStage::Compute);
    for (const GroupLayoutRecord* group : layout->groups) {
        if (group == nullptr || group->runtime_owned || group->joins.empty()) {
            built.emplace_back();  // runtime-owned (RT arena / mesh output) or empty padding group
            continue;
        }
        const uint32_t stages = is_compute ? d3d::WebGpuStage::Compute
                                           : group_stage_mask(group->entries, pipeline_stages);
        built.push_back(d3d::BindGroupPlan::build(root_signature, group->joins, stages));
    }
    std::lock_guard lock(plan_cache_->mutex);
    auto& slot = plan_cache_->entries[key];
    if (auto existing = slot.lock()) {
        return existing;
    }
    std::weak_ptr<BindGroupPlanCache> weak_cache = plan_cache_;
    auto* raw = new BindGroupPlanVec(std::move(built));
    SharedBindGroupPlans sp(raw, [weak_cache, key](const BindGroupPlanVec* ptr) {
        delete ptr;
        if (auto cache = weak_cache.lock()) {
            std::lock_guard cache_lock(cache->mutex);
            const auto it = cache->entries.find(key);
            if (it != cache->entries.end() && it->second.expired()) {
                cache->entries.erase(it);
            }
        }
    });
    slot = sp;
    return sp;
}

std::unique_ptr<GraphicsPipelineState> StateBridgeDevice::create_graphics_pipeline_state(
    const pso::D3D12GraphicsPsoDesc& desc,
    const d3d::RootSignature* root_signature) {
    pso::PipelineKeyOptions key_options;
    key_options.features = options_.features;
    key_options.max_color_attachment_bytes_per_sample = options_.max_color_attachment_bytes_per_sample;
    // Sanitize depth-bias float fields (NaN, +/-Inf, -0.0f -> +0.0f) before PSO translation so
    // non-finite values neither poison WebGPU validation nor fragment the PipelineCache.
    pso::D3D12GraphicsPsoDesc sanitized = desc;
    sanitized.RasterizerState.SlopeScaledDepthBias =
        sanitize_depth_bias_float(desc.RasterizerState.SlopeScaledDepthBias);
    sanitized.RasterizerState.DepthBiasClamp = sanitize_depth_bias_float(desc.RasterizerState.DepthBiasClamp);
    std::unique_ptr<GraphicsPipelineState> state(new GraphicsPipelineState(sanitized, key_options));
    state->root_signature_ = root_signature;
    bool vs_known = true;
    bool ps_known = true;
    state->vs_module_id_ = module_id(desc.vs, &vs_known);
    state->fs_module_id_ = module_id(desc.ps, &ps_known);
    if (!vs_known || !ps_known) {
        state->diagnostics_ |= BridgeDiag::UnknownShaderModule;
    }
    state->layout_ = find_layout(desc.vs, desc.ps, &state->rect_list_expanded_);
    if (state->layout_ == nullptr) {
        state->diagnostics_ |= BridgeDiag::MissingPipelineLayout;
    } else if (root_signature == nullptr) {
        state->diagnostics_ |= BridgeDiag::BindGroupBuildFailed;
    } else {
        state->plans_ = intern_bind_group_plans(*root_signature, state->layout_,
                                                d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
        state->ro_pack_plan_ = build_ro_pack_plan(*root_signature, state->layout_,
                                                  d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
    }
    return state;
}

std::unique_ptr<ComputePipelineState> StateBridgeDevice::create_compute_pipeline_state(
    const pso::D3D12ComputePsoDesc& desc,
    const d3d::RootSignature* root_signature) {
    std::unique_ptr<ComputePipelineState> state(new ComputePipelineState());
    state->key_ = pso::make_compute_pipeline_key(desc);
    state->root_signature_ = root_signature;
    bool known = true;
    state->cs_module_id_ = module_id(desc.cs, &known);
    if (!known || state->cs_module_id_ == 0) {
        state->diagnostics_ |= BridgeDiag::UnknownShaderModule;
    }
    state->layout_ = find_layout(desc.cs, 0);
    if (state->layout_ == nullptr) {
        state->diagnostics_ |= BridgeDiag::MissingPipelineLayout;
    } else if (root_signature == nullptr) {
        state->diagnostics_ |= BridgeDiag::BindGroupBuildFailed;
    } else {
        state->plans_ = intern_bind_group_plans(*root_signature, state->layout_, d3d::WebGpuStage::Compute);
        state->ro_pack_plan_ = build_ro_pack_plan(*root_signature, state->layout_, d3d::WebGpuStage::Compute);
        state->st_spill_plan_ = build_st_spill_plan(*root_signature, state->layout_, d3d::WebGpuStage::Compute);
    }
    if (state->cs_module_id_ != 0) {
        state->pipeline_id_ = pipeline_cache_->acquire(state->key_).pipeline_id;
    }
    return state;
}

void StateBridgeDevice::release_pipeline_state(std::unique_ptr<GraphicsPipelineState> state, CommandEncoder& encoder) {
    if (state == nullptr) {
        return;
    }
    for (uint32_t id : state->pso_.release(*pipeline_cache_)) {
        if (is_resource_recorded(id)) {
            defer_destroy_resource(id);
        } else {
            destroy_or_defer_resource(id, encoder);
        }
    }
}

// =====================================================================================================
// CommandListBridge
// =====================================================================================================

namespace {

// Tracks which CommandListBridge is currently executing BindGroupCache::get_or_build /
// refresh_table_entries on this thread so a re-entrant unregister_resource (e.g. from
// Device::ensure_address_texture LRU eviction during MemorySlotSource::view) queues its
// invalidation instead of mutating BindGroupCache mid-lookup.
thread_local CommandListBridge* t_building_bridge = nullptr;

struct BuildingBridgeGuard {
    CommandListBridge* prev = nullptr;
    explicit BuildingBridgeGuard(CommandListBridge* self) noexcept : prev(t_building_bridge) {
        t_building_bridge = self;
    }
    ~BuildingBridgeGuard() noexcept { t_building_bridge = prev; }
};

pso::TrackerOptions tracker_options(const BridgeOptions& options) {
    pso::TrackerOptions t;
    t.mid_pass_clear = options.mid_pass_clear;
    t.features = options.features;
    t.max_texture_dimension_2d = options.max_texture_dimension_2d;
    t.elide_unused_dynamic_state = options.elide_unused_dynamic_state;
    return t;
}

}  // namespace

CommandListBridge::CommandListBridge(StateBridgeDevice& device, CommandEncoder& encoder)
    : device_(device),
      encoder_(encoder),
      tracker_(tracker_options(device.options())),
      resource_states_(device.resource_states_),
      budget_owner_id_(device.allocate_budget_owner_id()) {
    bind_groups_.set_slot_source(device.options().slot_source);
    ro_pack_resolve_cache_.set_slot_source(device.options().slot_source);
    st_spill_resolve_cache_.set_slot_source(device.options().slot_source);
    g_live_command_lists.fetch_add(1, std::memory_order_relaxed);
    device_.attach_bridge(this);
    Reset();
}

CommandListBridge::~CommandListBridge() {
    const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::ListDestroyed);
    // A released list takes its cached WebGPU bind groups with it: without this every list the
    // title creates and releases left its bind groups alive on the host for the rest of the run.
    // Deferred, because a group may still be referenced by a recording submitted this frame.
    {
        std::lock_guard lock(cache_mutex_);
        unpin_all_budget_bind_groups_locked();
        std::vector<uint32_t> ids;
        bind_groups_.clear(&ids);
        warm_evict_scratch_.clear();
        // #663: a shared group appears once per cache entry naming it: destroyed once (or parked
        // in the device warm pool when in device-shared mode).
        ids.erase(std::remove_if(ids.begin(), ids.end(),
                                 [&](uint32_t id) { return !release_bind_group_locked(id, true, &warm_evict_scratch_); }),
                  ids.end());
        shared_groups_.clear();
        shared_by_content_.clear();
        if (device_.is_device_shared_mode()) {
            for (const uint32_t id : refresh_owned_ids_) {
                if (release_bind_group_locked(id, true, &warm_evict_scratch_)) {
                    ids.push_back(id);
                }
            }
        } else {
            ids.insert(ids.end(), refresh_owned_ids_.begin(), refresh_owned_ids_.end());
        }
        refresh_owned_ids_.clear();
        ids.insert(ids.end(), warm_evict_scratch_.begin(), warm_evict_scratch_.end());
        warm_evict_scratch_.clear();
        for (const auto& kv : empty_bind_groups_) {
            ids.push_back(kv.second);
        }
        empty_bind_groups_.clear();
        for (const uint32_t id : ids) {
            device_.bind_group_budget().untrack(id, /*was_evicted=*/false);
            device_.defer_destroy_resource(id);
        }
    }
    clear_recorded_resources(true);  // an unexecuted list's references leave the device counts with it
    device_.detach_bridge(this);
    g_live_command_lists.fetch_sub(1, std::memory_order_relaxed);
}

void CommandListBridge::invalidate_resources_locked(std::span<const uint32_t> resource_ids,
                                                    std::span<const uint32_t> view_ids,
                                                    std::vector<uint32_t>* retired_bgs) {
    if (resource_ids.empty() && view_ids.empty()) {
        return;
    }
    std::vector<uint32_t> local_retired;
    std::vector<uint64_t> evicted_hashes;
    bind_groups_.evict_resources_and_views(resource_ids, view_ids, &local_retired, &evicted_hashes);
    for (const uint64_t h : evicted_hashes) {
        invalidated_key_hashes_.insert(h);
    }
    // An LRU reclaim invalidates hundreds of ids at once: search those sorted, not linearly per entry.
    constexpr size_t kLinearSearchMax = 16;
    std::vector<uint32_t> sorted_resources;
    std::vector<uint32_t> sorted_views;
    if (resource_ids.size() > kLinearSearchMax) {
        sorted_resources.assign(resource_ids.begin(), resource_ids.end());
        std::sort(sorted_resources.begin(), sorted_resources.end());
        resource_ids = sorted_resources;
    }
    if (view_ids.size() > kLinearSearchMax) {
        sorted_views.assign(view_ids.begin(), view_ids.end());
        std::sort(sorted_views.begin(), sorted_views.end());
        view_ids = sorted_views;
    }
    auto contains = [](std::span<const uint32_t> ids, uint32_t id) noexcept -> bool {
        if (id == 0) {
            return false;
        }
        if (ids.size() > kLinearSearchMax) {
            return std::binary_search(ids.begin(), ids.end(), id);
        }
        for (const uint32_t candidate : ids) {
            if (candidate == id) {
                return true;
            }
        }
        return false;
    };
    // The filters skip the scans when no id can match (see InvalidationIdFilter); a full scan rebuilds
    // its filter from what remains.
    if (!redirects_.empty() && redirect_filter_.may_hold_any(resource_ids, {})) {
        redirect_filter_.clear();
        for (auto it = redirects_.begin(); it != redirects_.end();) {
            const bool match = std::any_of(it->second.begin(), it->second.end(), [&](const StorageRedirect& r) {
                return contains(resource_ids, r.texture) || contains(resource_ids, r.intermediate);
            });
            if (match) {
                if (it->first != 0 &&
                    std::find(local_retired.begin(), local_retired.end(), it->first) == local_retired.end()) {
                    local_retired.push_back(it->first);
                }
                it = redirects_.erase(it);
            } else {
                note_redirect_ids(it->second);
                ++it;
            }
        }
    }
    for (const uint32_t bg_id : local_retired) {
        for (MemoryBindGroup& m : memory_groups_) {
            if (m.built.gpu_id == bg_id) {
                m.invalidated = true;
            }
        }
        const bool last_ref = release_bind_group_locked(bg_id, false, nullptr);
        if (!last_ref && !device_.is_device_shared_mode()) {
            continue;  // #663: a shared group still named by a cache entry the retire did not evict
        }
        redirects_.erase(bg_id);
        forget_bound_bind_group_locked(bg_id);
        if (!last_ref) {
            continue;  // Another command list still holds a ref to this device-shared group.
        }
        device_.bind_group_budget().untrack(bg_id, /*was_evicted=*/false);
        ++stats_.bind_groups_invalidated;
        invalidated_bgs_to_retire_.push_back(bg_id);
        if (retired_bgs != nullptr) {
            retired_bgs->push_back(bg_id);
        }
    }
    if (memory_groups_.empty() || !memory_filter_.may_hold_any(resource_ids, view_ids)) {
        return;
    }
    memory_filter_.clear();
    for (MemoryBindGroup& m : memory_groups_) {
        note_memory_group_ids(m.built);  // an invalidated group is still refreshed (and kept) later
        if (!m.recorded_redirects.empty()) {
            const size_t before = m.recorded_redirects.size();
            m.recorded_redirects.erase(
                std::remove_if(m.recorded_redirects.begin(), m.recorded_redirects.end(),
                               [&](const StorageRedirect& r) {
                                   return contains(resource_ids, r.texture) || contains(resource_ids, r.intermediate);
                               }),
                m.recorded_redirects.end());
            if (m.recorded_redirects.size() != before) {
                m.invalidated = true;
            }
            for (const StorageRedirect& r : m.recorded_redirects) {
                memory_filter_.set(r.texture, false);
                memory_filter_.set(r.intermediate, false);
            }
        }
        if (m.invalidated) {
            continue;
        }
        bool stale = false;
        for (const d3d::BindGroupEntry& e : m.built.entries) {
            if (contains(resource_ids, e.resource_id) || contains(resource_ids, e.view.resource_id) ||
                contains(resource_ids, e.view.counter_resource_id)) {
                stale = true;
                break;
            }
        }
        if (!stale && !view_ids.empty()) {
            for (const uint32_t vid : m.built.view_ids) {
                if (contains(view_ids, vid)) {
                    stale = true;
                    break;
                }
            }
        }
        if (stale) {
            m.invalidated = true;
        }
    }
}

void CommandListBridge::note_memory_group_ids(const d3d::CachedBindGroup& built) noexcept {
    for (const d3d::BindGroupEntry& e : built.entries) {
        memory_filter_.set(e.resource_id, false);
        memory_filter_.set(e.view.resource_id, false);
        memory_filter_.set(e.view.counter_resource_id, false);
    }
    for (const uint32_t vid : built.view_ids) {
        memory_filter_.set(vid, true);
    }
}

void CommandListBridge::note_redirect_ids(const std::vector<StorageRedirect>& redirects) noexcept {
    for (const StorageRedirect& r : redirects) {
        redirect_filter_.set(r.texture, false);
        redirect_filter_.set(r.intermediate, false);
    }
}

bool CommandListBridge::try_invalidate_immediately(std::span<const uint32_t> resource_ids,
                                                   std::span<const uint32_t> view_ids,
                                                   std::vector<uint32_t>* retired_bgs) {
    if (t_building_bridge == this) {
        return false;
    }
    std::unique_lock lock(cache_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return false;
    }
    foreign_cache_access_ = true;
    invalidate_resources_locked(resource_ids, view_ids, retired_bgs);
    foreign_cache_access_ = false;
    return true;
}

void CommandListBridge::queue_invalidation(std::span<const uint32_t> resource_ids,
                                           std::span<const uint32_t> view_ids) {
    std::lock_guard lock(pending_mutex_);
    pending_invalidated_resources_.insert(pending_invalidated_resources_.end(), resource_ids.begin(),
                                          resource_ids.end());
    pending_invalidated_views_.insert(pending_invalidated_views_.end(), view_ids.begin(), view_ids.end());
    pending_invalidation_epoch_.fetch_add(1, std::memory_order_release);
}

void CommandListBridge::drain_invalidations_locked(bool include_budget_evictions) {
    constexpr size_t kDeferredBudgetValve = 1024u;
    const bool need_crit = pending_invalidation_epoch_.load(std::memory_order_acquire) != seen_invalidation_epoch_;
    const bool need_budget =
        (include_budget_evictions || pending_budget_count_.load(std::memory_order_relaxed) >= kDeferredBudgetValve) &&
        pending_budget_epoch_.load(std::memory_order_acquire) != seen_budget_epoch_;
    if (!need_crit && !need_budget) {
        return;
    }
    const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::BudgetDrained);
    std::vector<uint32_t> resources, views, budget_evictions, bound_forgets;
    {
        std::lock_guard lock(pending_mutex_);
        if (need_crit) {
            resources.swap(pending_invalidated_resources_);
            views.swap(pending_invalidated_views_);
            bound_forgets.swap(pending_bound_forgets_);
            seen_invalidation_epoch_ = pending_invalidation_epoch_.load(std::memory_order_relaxed);
        }
        if (need_budget) {
            budget_evictions.swap(pending_budget_evictions_);
            pending_budget_count_.store(0u, std::memory_order_relaxed);
            seen_budget_epoch_ = pending_budget_epoch_.load(std::memory_order_relaxed);
        }
    }
    for (const uint32_t bg_id : bound_forgets) {
        forget_bound_bind_group_locked(bg_id);
    }
    std::vector<uint32_t> retired_bgs;
    if (!resources.empty() || !views.empty()) {
        invalidate_resources_locked(resources, views, &retired_bgs);
        ro_pack_resolve_cache_.clear(nullptr); ro_pack_strides_.clear(); sbuf_stride_written_.reset();
        st_spill_resolve_cache_.clear(nullptr);
    }
    if (!budget_evictions.empty()) {
        evict_budget_bind_groups_locked(budget_evictions, &retired_bgs);
    }
    for (const uint32_t bg_id : retired_bgs) {
        device_.defer_destroy_resource(bg_id);
    }
}

void CommandListBridge::pin_budget_bind_group_locked(uint32_t bg_id) {
    if (bg_id != 0 && pinned_budget_set_.insert(bg_id).second) {
        pinned_budget_bgs_.push_back(bg_id);
        device_.bind_group_budget().pin(bg_id);
    }
}

void CommandListBridge::note_prepinned_budget_bind_group_locked(uint32_t bg_id) {
    if (bg_id == 0) {
        return;
    }
    if (pinned_budget_set_.insert(bg_id).second) {
        pinned_budget_bgs_.push_back(bg_id);
    } else {
        device_.bind_group_budget().unpin(bg_id);
    }
}

void CommandListBridge::track_and_pin_budget_bind_group_locked(uint32_t bg_id) {
    if (bg_id == 0) {
        return;
    }
    if (pinned_budget_set_.insert(bg_id).second) {
        pinned_budget_bgs_.push_back(bg_id);
        device_.bind_group_budget().track_pinned(bg_id, budget_owner_id_);
    } else {
        device_.bind_group_budget().track(bg_id, budget_owner_id_);
    }
}

void CommandListBridge::unpin_all_budget_bind_groups_locked() {
    if (pinned_budget_bgs_.empty()) {
        return;
    }
    device_.bind_group_budget().unpin_batch(pinned_budget_bgs_);
    prune::clear_and_trim_vector(pinned_budget_bgs_, prune::kCmdListEntryFloor);
    prune::clear_and_trim_hash_container(pinned_budget_set_, prune::kCmdListHashBucketFloor);
}

void CommandListBridge::try_unpin_if_executed() {
    if (t_building_bridge == this) {
        return;
    }
    std::unique_lock cache_lock(cache_mutex_, std::try_to_lock);
    if (!cache_lock.owns_lock()) {
        return;
    }
    bool can_unpin = false;
    {
        std::lock_guard rec_lock(recorded_mutex_);
        can_unpin = executed_;
    }
    if (can_unpin) {
        unpin_all_budget_bind_groups_locked();
    }
}

void CommandListBridge::evict_budget_bind_groups_locked(std::span<const uint32_t> candidate_ids,
                                                        std::vector<uint32_t>* to_destroy) {
    if (candidate_ids.empty()) return;
    // #2419: O(k) exact gpu_id index lookup — pinned_budget_set_ is queried only on actual hits!
    auto skip_pinned = [](uint32_t id, void* ctx) -> bool {
        return static_cast<const std::unordered_set<uint32_t>*>(ctx)->count(id) != 0;
    };
    const bool has_pins = !pinned_budget_set_.empty();
    std::vector<uint32_t> evicted_ids;
    bind_groups_.evict_gpu_ids(candidate_ids, &evicted_ids, nullptr, has_pins ? +skip_pinned : nullptr,
                               has_pins ? &pinned_budget_set_ : nullptr);
    if (!evicted_ids.empty()) {
        if (!memory_groups_.empty()) {
            std::vector<uint32_t> sorted_evicted = evicted_ids;
            std::sort(sorted_evicted.begin(), sorted_evicted.end());
            for (MemoryBindGroup& m : memory_groups_) {
                if (m.built.gpu_id != 0 &&
                    std::binary_search(sorted_evicted.begin(), sorted_evicted.end(), m.built.gpu_id)) {
                    m.invalidated = true;
                }
            }
        }
        if (device_.is_device_shared_mode()) {
            for (const uint32_t bg_id : evicted_ids) {
                redirects_.erase(bg_id);
                forget_bound_bind_group_locked(bg_id);
            }
            device_.release_shared_bind_groups_batch(evicted_ids, /*count_budget_evict=*/true, to_destroy);
        } else {
            std::vector<uint32_t> batch_destroy;
            batch_destroy.reserve(evicted_ids.size());
            for (const uint32_t bg_id : evicted_ids) {
                if (!release_bind_group_locked(bg_id, /*allow_warm_park=*/false, nullptr, /*count_budget_evict=*/true)) {
                    continue;
                }
                redirects_.erase(bg_id);
                forget_bound_bind_group_locked(bg_id);
                batch_destroy.push_back(bg_id);
            }
            if (!batch_destroy.empty()) {
                device_.bind_group_budget().untrack_batch(batch_destroy, /*was_evicted=*/true);
                if (to_destroy != nullptr) {
                    to_destroy->insert(to_destroy->end(), batch_destroy.begin(), batch_destroy.end());
                }
            }
        }
    }
    if (!empty_bind_groups_.empty()) {
        std::vector<uint32_t> sorted_ids;
        std::span<const uint32_t> ids = candidate_ids;
        if (!std::is_sorted(ids.begin(), ids.end())) {
            sorted_ids.assign(ids.begin(), ids.end());
            std::sort(sorted_ids.begin(), sorted_ids.end());
            ids = sorted_ids;
        }
        std::vector<uint32_t> empty_evicted;
        for (auto it = empty_bind_groups_.begin(); it != empty_bind_groups_.end();) {
            const uint32_t id = it->second;
            if ((!has_pins || pinned_budget_set_.count(id) == 0) && std::binary_search(ids.begin(), ids.end(), id)) {
                it = empty_bind_groups_.erase(it);
                forget_bound_bind_group_locked(id);
                empty_evicted.push_back(id);
            } else {
                ++it;
            }
        }
        if (!empty_evicted.empty()) {
            device_.bind_group_budget().untrack_batch(empty_evicted, /*was_evicted=*/true);
            if (to_destroy != nullptr) {
                to_destroy->insert(to_destroy->end(), empty_evicted.begin(), empty_evicted.end());
            }
        }
    }
}

bool CommandListBridge::try_evict_budget_bind_groups(std::span<const uint32_t> candidate_ids,
                                                     std::vector<uint32_t>* to_destroy) {
    if (t_building_bridge == this) {
        return false;
    }
    std::unique_lock lock(cache_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return false;
    }
    foreign_cache_access_ = true;
    std::vector<uint32_t> queued;
    if (pending_budget_epoch_.load(std::memory_order_acquire) != seen_budget_epoch_) {
        std::lock_guard plock(pending_mutex_);
        queued.swap(pending_budget_evictions_);
        pending_budget_count_.store(0u, std::memory_order_relaxed);
        seen_budget_epoch_ = pending_budget_epoch_.load(std::memory_order_relaxed);
    }
    if (!queued.empty()) evict_budget_bind_groups_locked(queued, to_destroy);
    evict_budget_bind_groups_locked(candidate_ids, to_destroy);
    foreign_cache_access_ = false;
    return true;
}

void CommandListBridge::forget_bound_bind_group_locked(uint32_t bg_id) {
    if (foreign_cache_access_) {
        std::lock_guard lock(pending_mutex_);
        pending_bound_forgets_.push_back(bg_id);
        pending_invalidation_epoch_.fetch_add(1, std::memory_order_release);
        return;
    }
    scoped_bind_groups_.erase(bg_id);
    cl_hot_.forget_bg(bg_id);
    for (BoundGroup& b : render_groups_) {
        if (b.bind_group_id == bg_id) {
            b.bind_group_id = 0;
            b.meta_flags = 0;
            b.clear_offsets();
        }
    }
    for (BoundGroup& b : compute_groups_) {
        if (b.bind_group_id == bg_id) {
            b.bind_group_id = 0;
            b.meta_flags = 0;
            b.clear_offsets();
        }
    }
}

void CommandListBridge::queue_budget_eviction(std::span<const uint32_t> candidate_ids) {
    if (candidate_ids.empty()) return;
    std::lock_guard lock(pending_mutex_);
    gpu::merge_capped_unique_budget_ids(pending_budget_evictions_, candidate_ids, 4096u);
    pending_budget_count_.store(pending_budget_evictions_.size(), std::memory_order_relaxed);
    pending_budget_epoch_.fetch_add(1, std::memory_order_release);
}

void CommandListBridge::flush_invalidations() {
    std::lock_guard lock(cache_mutex_);
    drain_invalidations_locked();
}

size_t CommandListBridge::cached_bind_group_count() const {
    std::lock_guard lock(cache_mutex_);
    return bind_groups_.size();
}

void CommandListBridge::note_recorded_resource(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    const uint64_t cur_epoch = device_.frame_flush_epoch();
    bool need_device_note = true;
    {
        std::lock_guard lock(recorded_mutex_);
        const bool was_empty = recorded_resources_.empty();
        const bool inserted = recorded_resources_.insert(resource_id).second;
        if (inserted && !executed_) {
            device_.recorded_counts_.add(resource_id);
        }
        need_device_note = cl_hot_.sync_and_should_note_single(cur_epoch, was_empty, inserted);
    }
    if (need_device_note) {
        device_.note_resource_used(resource_id);
    }
}

void CommandListBridge::add_recorded_resource(uint32_t resource_id) {
    if (resource_id == 0) {
        return;
    }
    std::lock_guard lock(recorded_mutex_);
    if (recorded_resources_.insert(resource_id).second && !executed_) {
        device_.recorded_counts_.add(resource_id);
    }
}

void CommandListBridge::note_recorded_resources(std::span<const uint32_t> resource_ids) {
    if (resource_ids.empty()) {
        return;
    }
    const uint64_t cur_epoch = device_.frame_flush_epoch();
    std::array<uint32_t, 64> stack_new{};
    size_t stack_count = 0;
    std::vector<uint32_t> heap_new;
    bool forward_all = false;
    {
        std::lock_guard lock(recorded_mutex_);
        forward_all = cl_hot_.sync_batch_forward_all(cur_epoch, recorded_resources_.empty());
        for (const uint32_t resource_id : resource_ids) {
            if (resource_id == 0 || !recorded_resources_.insert(resource_id).second) {
                continue;
            }
            if (!executed_) {
                device_.recorded_counts_.add(resource_id);
            }
            if (!forward_all) {
                if (heap_new.empty() && stack_count < stack_new.size()) {
                    stack_new[stack_count++] = resource_id;
                } else {
                    if (heap_new.empty()) {
                        heap_new.assign(stack_new.begin(), stack_new.begin() + stack_count);
                    }
                    heap_new.push_back(resource_id);
                }
            }
        }
    }
    if (forward_all) {
        device_.note_resources_used(resource_ids);
    } else if (!heap_new.empty()) {
        device_.note_resources_used(heap_new);
    } else if (stack_count != 0) {
        device_.note_resources_used(std::span<const uint32_t>(stack_new.data(), stack_count));
    }
}

bool CommandListBridge::has_recorded_resource(uint32_t resource_id) const {
    if (resource_id == 0) {
        return false;
    }
    std::lock_guard lock(recorded_mutex_);
    return !executed_ && recorded_resources_.count(resource_id) != 0;
}

// The device's recorded_counts_ hold each id of recorded_resources_ once while !executed_: every
// change of either moves the counts with it, under recorded_mutex_ (#2419).
void CommandListBridge::clear_recorded_resources(bool executed) {
    std::lock_guard lock(recorded_mutex_);
    if (!executed_) {
        device_.recorded_counts_.release_all(recorded_resources_);
    }
    if (!recorded_resources_.empty()) {
        prune::clear_and_trim_hash_container(recorded_resources_, prune::kCmdListHashBucketFloor);
    }
    cl_hot_.on_clear_recorded();
    executed_ = executed;
}

void CommandListBridge::pin_in_frame_until_submitted() {
    std::vector<uint32_t> snapshot;
    {
        std::lock_guard lock(recorded_mutex_);
        // #2419: not executed until mark_submitted(). Set here, another thread's
        // advance_present_frame between this refresh and the submit stopped pinning the list's
        // groups and wrote their DestroyResource ahead of its packets ("unknown bind group").
        // A re-executed list is in flight again too.
        if (executed_) {
            device_.recorded_counts_.add_all(recorded_resources_);
        }
        executed_ = false;
        snapshot.assign(recorded_resources_.begin(), recorded_resources_.end());
    }
    device_.note_resources_used(snapshot);
}

void CommandListBridge::mark_submitted() {
    std::lock_guard lock(recorded_mutex_);
    if (!executed_) {
        device_.recorded_counts_.release_all(recorded_resources_);
    }
    executed_ = true;
}

void CommandListBridge::note_bind_group_used_locked(const d3d::CachedBindGroup& cached,
                                                    uint32_t bind_group_id,
                                                    uint64_t bg_key,
                                                    bool allow_dedup) {
    const uint64_t cur_epoch = device_.frame_flush_epoch();
    if (allow_dedup && cl_hot_.is_bg_noted(bind_group_id, bg_key, cur_epoch)) {
        return;
    }
    std::vector<uint32_t>& ids = used_ids_scratch_;
    ids.clear();
    ids.push_back(bind_group_id);
    for (const d3d::BindGroupEntry& e : cached.entries) {
        if (e.resource_id != 0) ids.push_back(e.resource_id);
        if (e.view.resource_id != 0 && e.view.resource_id != e.resource_id) ids.push_back(e.view.resource_id);
        if (e.view.counter_resource_id != 0) ids.push_back(e.view.counter_resource_id);
    }
    for (const d3d::CachedBindGroup::Relocation& r : cached.relocations) {
        if (r.buffer_id != 0) ids.push_back(r.buffer_id);
    }
    if (!redirects_.empty()) {
        if (const auto it = redirects_.find(bind_group_id); it != redirects_.end()) {
            for (const StorageRedirect& r : it->second) {
                ids.push_back(r.texture);
                ids.push_back(r.intermediate);
            }
        }
    }
    note_recorded_resources(ids);
    cl_hot_.mark_bg_noted(bind_group_id, bg_key, cur_epoch);
}

void CommandListBridge::Reset(GraphicsPipelineState* initial_state) {
    prune::clear_and_trim_vector(dispatch_written_, prune::kCmdListEntryFloor);
    dyn_list_serial_ = 0;
    prune::clear_and_trim_vector(rt_ranges_, prune::kCmdListEntryFloor);
    ro_pack_resolve_cache_.clear(nullptr); ro_pack_strides_.clear(); sbuf_stride_written_.reset();
    st_spill_resolve_cache_.clear(nullptr);
    pending_st_spill_active_ = false;
    pending_st_spill_slice_ = {};
    clamp_batch_.close();
    dispatch_clamp_batch_.close();
    pass_home_tracker_.clear();
    tex_sync_dedup_.clear();
    cl_hot_.reset_recording();
    group3_mru_.reset();
    // descriptor table bases), so it grew for the whole run, each entry a live WebGPU bind group,
    // until the browser renderer process ran out of memory (~215 s, #726). The previous recording
    // is finished here, so dropped bind groups are destroyed at the head of the new one (or
    // deferred past Present if still referenced in the current frame).
    clear_recorded_resources(false);
    executions_ = 0;
    {
        const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::EpochEvict);
        std::lock_guard lock(cache_mutex_);
        unpin_all_budget_bind_groups_locked();
        drain_invalidations_locked();
        std::vector<uint32_t> retired_bgs;
        retired_bgs.swap(invalidated_bgs_to_retire_);
        if (!device_.is_device_shared_mode()) {
            for (const uint32_t bg_id : retired_bgs) {
                device_.take_deferred_destroy(bg_id, encoder_);
            }
        }
        std::vector<uint32_t> evicted;
        const bool pressure = d3d::descriptor_live_counts().cached_bind_groups > kGlobalCachedBindGroups ||
                              device_.bind_group_budget().under_pressure();
        bind_groups_.end_epoch(kMaxCachedBindGroups, &evicted, pressure ? kPressureCachedBindGroups : kMaxCachedBindGroups);
        warm_evict_scratch_.clear();
        for (const uint32_t id : evicted) {
            if (!release_bind_group_locked(id, true, &warm_evict_scratch_, /*count_budget_evict=*/true)) {
                continue;  // #663: still named by another cache entry (or parked in device warm pool)
            }
            device_.bind_group_budget().untrack(id, /*was_evicted=*/true);
            redirects_.erase(id);
            if (device_.is_device_shared_mode()) {
                device_.defer_destroy_resource(id);
            } else {
                device_.destroy_or_defer_resource(id, encoder_);
            }
        }
        prune::clear_and_trim_vector(render_groups_, prune::kCmdListEntryFloor);
        prune::clear_and_trim_vector(compute_groups_, prune::kCmdListEntryFloor);
        prune::clear_and_trim_hash_container(scoped_bind_groups_, prune::kCmdListHashBucketFloor);
        prune::clear_and_trim_vector(memory_groups_, prune::kCmdListEntryFloor);
        prune::clear_and_trim_hash_container(memory_group_index_, prune::kCmdListHashBucketFloor);
        memory_filter_.clear();
        prune::clear_and_trim_vector(slot_traces_, prune::kCmdListEntryFloor);
        const bind_group_trace::ReasonScope refresh_reason(bind_group_trace::Reason::RefreshOwned);
        if (device_.is_device_shared_mode()) {
            for (const uint32_t id : refresh_owned_ids_) {
                if (release_bind_group_locked(id, true, &warm_evict_scratch_)) {
                    device_.bind_group_budget().untrack(id, /*was_evicted=*/false);
                    device_.defer_destroy_resource(id);
                }
            }
        } else {
            for (const uint32_t id : refresh_owned_ids_) {
                device_.bind_group_budget().untrack(id, /*was_evicted=*/false);
                device_.destroy_or_defer_resource(id, encoder_);
            }
        }
        prune::clear_and_trim_vector(refresh_owned_ids_, prune::kCmdListEntryFloor);
        for (const uint32_t wid : warm_evict_scratch_) {
            device_.defer_destroy_resource(wid);
        }
        prune::clear_and_trim_vector(warm_evict_scratch_, prune::kCmdListEntryFloor);
    }
    if (device_.bind_group_budget().over_limit()) {  // this list just unpinned: new candidates
        device_.enforce_bind_group_budget(device_.is_device_shared_mode() ? nullptr : &encoder_, /*force=*/true);
    }
    tracker_.reset();
    uav_dummy_target_ = {};
    root_args_.reset();
    resource_states_.reset();
    usage_scope_.clear();
    pass_resources_.clear();
    prune::clear_and_trim_vector(usage_conflicts_, prune::kCmdListEntryFloor);
    graphics_pso_ = nullptr;
    compute_pso_ = nullptr;
    mesh_pso_ = nullptr;
    last_unresolved_detail_ = nullptr;
    last_unresolved_reason_mask_ = 0;
    vertex_buffers_ = {};
    pass_vertex_buffers_ = {};
    active_vertex_slots_ = 0;
    index_buffer_ = {};
    pass_index_buffer_ = {};
    render_pass_open_ = false;
    render_pass_begin_at_ = kNoPacket;
    compute_pass_valid_ = false;
    compute_pipeline_bound_ = 0;
    for (auto& point : root_uploads_) {
        for (RootConstantUpload& upload : point) {
            upload.valid = false;
        }
    }
    for (auto& point : sliced_root_uploads_) {
        for (RootConstantUpload& upload : point) {
            upload.valid = false;
        }
    }
    sliced_root_upload_next_ = {};
    copy_params_.clear();
    ring_coalescer_.reset();
    ro_pack_segments_.clear();
    ring_laps_ = {};
    diagnostics_ = 0;
    stats_ = BridgeStats{};
    open_ = true;
    if (initial_state != nullptr) {
        SetPipelineState(initial_state);
    }
}

bool CommandListBridge::writable() noexcept {
    if (!open_) {
        diagnostics_ |= BridgeDiag::CommandListClosed;
        return false;
    }
    return true;
}

void CommandListBridge::Close() {
    clamp_batch_.close();
    dispatch_clamp_batch_.close();
    tex_sync_dedup_.clear();
    if (!writable()) {
        return;
    }
    ring_coalescer_.flush(encoder_);
    tracker_.close();
    drain_events();
    {
        std::lock_guard lock(cache_mutex_);
        drain_invalidations_locked();
    }
    open_ = false;
}

void CommandListBridge::Present() {
    const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::Present);
    if (open_) {
        ring_coalescer_.flush(encoder_);
        tracker_.flush_pending_clears();
        tracker_.end_render_pass();
        drain_events();
    }
    {
        std::lock_guard lock(cache_mutex_);
        unpin_all_budget_bind_groups_locked();
        drain_invalidations_locked();
        invalidated_bgs_to_retire_.clear();
    }
    clear_recorded_resources(true);
    if (device_.bind_group_budget().over_limit()) {
        device_.enforce_bind_group_budget(nullptr, /*force=*/true);
    }
    device_.present(encoder_);
}

void CommandListBridge::SetPipelineState(GraphicsPipelineState* state) {
    if (!writable()) {
        return;
    }
    graphics_pso_ = state;
    mesh_pso_ = nullptr;
    tracker_.SetPipelineState(state != nullptr ? &state->pso_ : nullptr);
}

void CommandListBridge::SetMeshPipelineState(MeshPipelineState* state) {
    if (!writable()) {
        return;
    }
    mesh_pso_ = state;
    graphics_pso_ = (state != nullptr && state->materialized()) ? state->draw_.get() : nullptr;
    tracker_.SetPipelineState(graphics_pso_ != nullptr ? &graphics_pso_->pso_ : nullptr);
}

void CommandListBridge::SetComputePipelineState(ComputePipelineState* state) {
    if (!writable()) {
        return;
    }
    compute_pso_ = state;
}

void CommandListBridge::OMSetRenderTargets(uint32_t num_render_target_descriptors,
                                           const d3d::CpuDescriptorHandle* render_target_descriptors,
                                           bool rts_single_handle_to_descriptor_range,
                                           const d3d::CpuDescriptorHandle* depth_stencil_descriptor) {
    if (!writable()) {
        return;
    }
    std::array<uint64_t, pso::kMaxColorTargets> handles{};
    const uint32_t n = std::min(num_render_target_descriptors, pso::kMaxColorTargets);
    if (render_target_descriptors != nullptr) {
        const uint32_t copy = rts_single_handle_to_descriptor_range ? std::min(n, 1u) : n;
        for (uint32_t i = 0; i < copy; ++i) {
            handles[i] = render_target_descriptors[i].ptr;
        }
    }
    const uint64_t dsv = depth_stencil_descriptor != nullptr ? depth_stencil_descriptor->ptr : 0;
    om_attachments_.fill(0);
    uav_dummy_target_ = {};
    // Resolve each RTV/DSV descriptor once and populate om_attachments_ on the fly.
    struct SinglePassResolver final : pso::DescriptorViewResolver {
        SinglePassResolver(const StateBridgeDevice& d, std::array<uint32_t, pso::kMaxColorTargets + 1>& a) noexcept
            : dev(d), attachments(a) {}
        const StateBridgeDevice& dev;
        std::array<uint32_t, pso::kMaxColorTargets + 1>& attachments;
        mutable uint32_t next_rtv = 0;
        uint64_t rtv_descriptor_increment() const override { return dev.rtv_descriptor_increment(); }
        bool resolve_rtv(uint64_t cpu_handle, pso::RenderTargetViewInfo* out) const override {
            uint32_t res_id = 0;
            const bool ok = dev.resolve_rtv_with_resource(cpu_handle, out, &res_id);
            if (next_rtv < pso::kMaxColorTargets) {
                attachments[next_rtv++] = res_id;
            }
            return ok;
        }
        bool resolve_dsv(uint64_t cpu_handle, pso::DepthStencilViewInfo* out) const override {
            uint32_t res_id = 0;
            const bool ok = dev.resolve_dsv_with_resource(cpu_handle, out, &res_id);
            attachments[pso::kMaxColorTargets] = res_id;
            return ok;
        }
    };
    const SinglePassResolver resolver(device_, om_attachments_);
    tracker_.OMSetRenderTargets(n, render_target_descriptors != nullptr ? handles.data() : nullptr,
                                rts_single_handle_to_descriptor_range,
                                depth_stencil_descriptor != nullptr ? &dsv : nullptr, resolver);
    uint32_t pin_ids[pso::kMaxColorTargets + 1] = {};
    size_t pin_count = 0;
    for (const uint32_t id : om_attachments_) {
        if (id != 0) {
            pin_ids[pin_count++] = id;
        }
    }
    if (pin_count != 0) {
        note_recorded_resources(std::span<const uint32_t>(pin_ids, pin_count));
    }
}

void CommandListBridge::ClearRenderTargetView(d3d::CpuDescriptorHandle rtv,
                                              const float color_rgba[4],
                                              uint32_t num_rects,
                                              const pso::D3D12Rect* rects) {
    if (!writable()) {
        return;
    }
    pso::RenderTargetViewInfo info{};
    uint32_t res_id = 0;
    if (!device_.resolve_rtv_with_resource(rtv.ptr, &info, &res_id) || info.view_id == 0) {
        diagnostics_ |= BridgeDiag::UnknownTexture;
        return;
    }
    note_recorded_resource(res_id);
    tracker_.ClearRenderTargetView(info, color_rgba, num_rects, rects);
    drain_events();
}

void CommandListBridge::ClearDepthStencilView(d3d::CpuDescriptorHandle dsv,
                                              uint32_t clear_flags,
                                              float depth,
                                              uint8_t stencil,
                                              uint32_t num_rects,
                                              const pso::D3D12Rect* rects) {
    if (!writable()) {
        return;
    }
    pso::DepthStencilViewInfo info{};
    uint32_t res_id = 0;
    if (!device_.resolve_dsv_with_resource(dsv.ptr, &info, &res_id) || info.view_id == 0) {
        diagnostics_ |= BridgeDiag::UnknownTexture;
        return;
    }
    note_recorded_resource(res_id);
    tracker_.ClearDepthStencilView(info, clear_flags, depth, stencil, num_rects, rects);
    drain_events();
}

void CommandListBridge::OMSetBlendFactor(const float blend_factor[4]) {
    if (!writable()) {
        return;
    }
    if (blend_factor == nullptr) {
        tracker_.OMSetBlendFactor(nullptr);
        return;
    }
    const float clean[4] = {
        canonical_finite_float(blend_factor[0]),
        canonical_finite_float(blend_factor[1]),
        canonical_finite_float(blend_factor[2]),
        canonical_finite_float(blend_factor[3]),
    };
    tracker_.OMSetBlendFactor(clean);
}

void CommandListBridge::OMSetStencilRef(uint32_t stencil_ref) {
    if (writable()) {
        tracker_.OMSetStencilRef(stencil_ref);
    }
}

void CommandListBridge::RSSetViewports(uint32_t num_viewports, const pso::D3D12Viewport* viewports) {
    if (writable()) {
        tracker_.RSSetViewports(num_viewports, viewports);
    }
}

void CommandListBridge::RSSetScissorRects(uint32_t num_rects, const pso::D3D12Rect* rects) {
    if (writable()) {
        tracker_.RSSetScissorRects(num_rects, rects);
    }
}

void CommandListBridge::IASetPrimitiveTopology(pso::D3DPrimitiveTopology topology) {
    if (writable()) {
        tracker_.IASetPrimitiveTopology(topology);
    }
}

void CommandListBridge::IASetVertexBuffers(uint32_t start_slot,
                                           uint32_t num_views,
                                           const d3d12_xs::D3D12VertexBufferView* views) {
    if (!writable() || start_slot >= pso::kMaxVertexBuffers) {
        return;
    }
    const uint32_t count = std::min(num_views, pso::kMaxVertexBuffers - start_slot);
    std::array<uint32_t, pso::kMaxVertexBuffers> strides{};
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = start_slot + i;
        const VertexBinding next =
            views != nullptr ? VertexBinding{views[i].buffer_id, views[i].offset} : VertexBinding{};
        vertex_buffers_[slot] = next;
        if (next.buffer_id != 0) {
            active_vertex_slots_ |= 1u << slot;
        } else {
            active_vertex_slots_ &= ~(1u << slot);
        }
        strides[i] = views != nullptr ? views[i].stride_in_bytes : 0u;
    }
    tracker_.set_vertex_strides(start_slot, count, views != nullptr ? strides.data() : nullptr);
}

void CommandListBridge::IASetIndexBuffer(const d3d12_xs::D3D12IndexBufferView* view) {
    if (!writable()) {
        return;
    }
    index_buffer_ = view != nullptr ? *view : d3d12_xs::D3D12IndexBufferView{};
    if (view != nullptr && view->buffer_id != 0) {
        tracker_.set_index_format(to_wgpu_index_format(view->format));
    } else {
        tracker_.set_index_format(pso::WgpuIndexFormat::Undefined);
    }
}

d3d::Status CommandListBridge::SetDescriptorHeaps(uint32_t count, d3d::DescriptorHeap* const* heaps) {
    return writable() ? root_args_.set_descriptor_heaps(count, heaps) : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetGraphicsRootSignature(const d3d::RootSignature* signature) {
    return writable() ? root_args_.set_root_signature(d3d::BindPoint::Graphics, signature) : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetComputeRootSignature(const d3d::RootSignature* signature) {
    return writable() ? root_args_.set_root_signature(d3d::BindPoint::Compute, signature) : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetGraphicsRootDescriptorTable(uint32_t parameter_index, d3d::GpuDescriptorHandle base) {
    return writable() ? root_args_.set_descriptor_table(d3d::BindPoint::Graphics, parameter_index, base)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetComputeRootDescriptorTable(uint32_t parameter_index, d3d::GpuDescriptorHandle base) {
    return writable() ? root_args_.set_descriptor_table(d3d::BindPoint::Compute, parameter_index, base)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetGraphicsRoot32BitConstants(uint32_t parameter_index, uint32_t num_values,
                                                            const uint32_t* values, uint32_t dest_offset) {
    return writable() ? root_args_.set_root_constants(d3d::BindPoint::Graphics, parameter_index, num_values, values,
                                                      dest_offset)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetComputeRoot32BitConstants(uint32_t parameter_index, uint32_t num_values,
                                                           const uint32_t* values, uint32_t dest_offset) {
    return writable() ? root_args_.set_root_constants(d3d::BindPoint::Compute, parameter_index, num_values, values,
                                                      dest_offset)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetGraphicsRootConstantBufferView(uint32_t parameter_index, uint64_t gpu_address) {
    return writable() ? root_args_.set_root_view(d3d::BindPoint::Graphics, parameter_index, d3d::RootParameterType::Cbv,
                                                 gpu_address)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetComputeRootConstantBufferView(uint32_t parameter_index, uint64_t gpu_address) {
    return writable() ? root_args_.set_root_view(d3d::BindPoint::Compute, parameter_index, d3d::RootParameterType::Cbv,
                                                 gpu_address)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetGraphicsRootShaderResourceView(uint32_t parameter_index, uint64_t gpu_address) {
    return writable() ? root_args_.set_root_view(d3d::BindPoint::Graphics, parameter_index, d3d::RootParameterType::Srv,
                                                 gpu_address)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetComputeRootShaderResourceView(uint32_t parameter_index, uint64_t gpu_address) {
    return writable() ? root_args_.set_root_view(d3d::BindPoint::Compute, parameter_index, d3d::RootParameterType::Srv,
                                                 gpu_address)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetGraphicsRootUnorderedAccessView(uint32_t parameter_index, uint64_t gpu_address) {
    return writable() ? root_args_.set_root_view(d3d::BindPoint::Graphics, parameter_index, d3d::RootParameterType::Uav,
                                                 gpu_address)
                      : d3d::Status::InvalidArgument;
}

d3d::Status CommandListBridge::SetComputeRootUnorderedAccessView(uint32_t parameter_index, uint64_t gpu_address) {
    return writable() ? root_args_.set_root_view(d3d::BindPoint::Compute, parameter_index, d3d::RootParameterType::Uav,
                                                 gpu_address)
                      : d3d::Status::InvalidArgument;
}

// ---- Event translation ----

void CommandListBridge::drain_events() {
    const std::vector<pso::StateEvent>& events = tracker_.events();
    if (events.empty()) {
        return;
    }
    for (const pso::StateEvent& e : events) {
        switch (e.type) {
        case pso::StateEventType::BeginRenderPass:
            emit_begin_render_pass(tracker_.passes()[e.index]);
            break;
        case pso::StateEventType::EndRenderPass:
            if (render_pass_begin_at_ != kNoPacket && empty_pass_elision::try_elide(encoder_, render_pass_begin_at_)) {
                ++stats_.empty_passes_elided;
            } else {
                encoder_.emit_empty(GpuOpcode::EndRenderPass);
            }
            render_pass_begin_at_ = kNoPacket;
            end_usage_scope();
            render_pass_open_ = false;
            // Fragment storage bindings redirected to intermediates: what the pass wrote goes back.
            for (const StorageRedirect& r : pass_redirects_) {
                if (r.access != static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly)) {
                    emit_storage_conversion(r, false);
                }
            }
            if (!pass_redirects_.empty()) {
                pass_redirects_.clear();
                compute_pipeline_bound_ = 0;
                compute_groups_.clear();
                compute_pass_valid_ = false;
            }
            flush_pass_home_writebacks();
            break;
        case pso::StateEventType::SetPipeline: {
            // A pipeline the prewarm built with another layout than this state's is created again.
            pso::GraphicsPipelineKey rebuild_key{};
            const pso::GraphicsPipelineKey* key = e.pipeline_key;
            if (key == nullptr && graphics_pso_ != nullptr &&
                device_.note_pipeline_reached(e.pipeline_id, graphics_pso_->layout_, &rebuild_key)) {
                key = &rebuild_key;
            }
            const bool eager_rerequest = key == nullptr && graphics_pso_ != nullptr &&
                                         graphics_pso_->eager_.key() != nullptr &&
                                         graphics_pso_->eager_.claim_rerequest(e.pipeline_id);
            if (graphics_pso_ != nullptr && graphics_pso_->eager_.first_use()) {
                eager_pso::note_graphics_first_use(graphics_pso_->eager_, e.pipeline_id, key);
            }
            if (eager_rerequest) {  // sent eagerly before a device recovery, not drawn yet: send it again
                key = graphics_pso_->eager_.key();
                eager_pso::note_rerequested();
            }
            if (key != nullptr && graphics_pso_ != nullptr) {
                GpuCreateRenderPipeline2Payload payload{};
                payload.id = e.pipeline_id;
                payload.vs_module_id = graphics_pso_->vs_module_id_;
                payload.fs_module_id = graphics_pso_->fs_module_id_;
                if (graphics_pso_->layout_ != nullptr) {
                    device_.ensure_layout_emitted(graphics_pso_->layout_, encoder_);
                    payload.pipeline_layout_id = graphics_pso_->layout_->id;
                }
                std::memcpy(&payload.key, key, sizeof(payload.key));
                sanitize_render_pipeline_key(&payload.key, device_.options().features);
                device_.emit_device_object(payload.id, encoder_, [&](CommandEncoder& dst) {
                    dst.emit_pod(GpuOpcode::CreateRenderPipeline2, payload);
                });
                ++stats_.pipelines_created;
                diagnostics_ |= graphics_pso_->diagnostics_;
                device_.record_graphics_pipeline(*key, graphics_pso_->vs_module_id_,
                                                 graphics_pso_->fs_module_id_, graphics_pso_->layout_);
            }
            note_recorded_resource(e.pipeline_id);
            encoder_.set_pipeline(e.pipeline_id);
            break;
        }
        case pso::StateEventType::SetViewport: {
            const GpuSetViewportPayload p{e.viewport.x, e.viewport.y, e.viewport.width,
                                          e.viewport.height, e.viewport.min_depth, e.viewport.max_depth};
            encoder_.emit_pod(GpuOpcode::SetViewport, p);
            break;
        }
        case pso::StateEventType::SetScissorRect: {
            const GpuSetScissorRectPayload p{e.scissor.x, e.scissor.y, e.scissor.width, e.scissor.height};
            encoder_.emit_pod(GpuOpcode::SetScissorRect, p);
            break;
        }
        case pso::StateEventType::SetBlendConstant: {
            const GpuSetBlendConstantPayload p{
                canonical_finite_float(e.blend_constant[0]),
                canonical_finite_float(e.blend_constant[1]),
                canonical_finite_float(e.blend_constant[2]),
                canonical_finite_float(e.blend_constant[3]),
            };
            encoder_.emit_pod(GpuOpcode::SetBlendConstant, p);
            break;
        }
        case pso::StateEventType::SetStencilReference: {
            const GpuSetStencilReferencePayload p{e.stencil_reference};
            encoder_.emit_pod(GpuOpcode::SetStencilReference, p);
            break;
        }
        case pso::StateEventType::ClearFallback:
            // Partial-rect clears need a worker-side clear draw that ABI v2 does not have yet.
            ++stats_.clear_fallbacks_dropped;
            diagnostics_ |= BridgeDiag::ClearFallbackDropped;
            break;
        }
    }
    tracker_.clear_events();
}

void CommandListBridge::emit_begin_render_pass(const pso::RenderPassDesc& pass) {
    GpuBeginRenderPassPayload p{};
    p.color_count = std::min(pass.color_count, kGpuMaxColorAttachments);
    usage_scope_.clear();
    scoped_bind_groups_.clear();
    pass_resources_.clear();
    const ViewRecord* color_views[kGpuMaxColorAttachments] = {};
    bool color_is_dummy[kGpuMaxColorAttachments] = {};
    uint32_t att_ids[kGpuMaxColorAttachments * 2 + 2] = {};
    size_t att_id_count = 0;
    for (uint32_t i = 0; i < p.color_count; ++i) {
        const pso::ColorAttachmentDesc& c = pass.color[i];
        const bool is_uav_dummy = uav_dummy_target_.view_id != 0 && c.view_id == uav_dummy_target_.view_id;
        const ViewRecord* v = c.view_id != 0 ? device_.view(c.view_id) : nullptr;
        if ((v == nullptr || v->texture_id == 0) && !is_uav_dummy) {
            if (c.view_id != 0) {
                diagnostics_ |= BridgeDiag::UnknownTexture;
            }
            continue;
        }
        color_views[i] = v;
        color_is_dummy[i] = is_uav_dummy;
        if (v != nullptr && v->texture_id != 0) {
            att_ids[att_id_count++] = v->texture_id;
            if (v->resource_id != v->texture_id && v->resource_id != 0) {
                att_ids[att_id_count++] = v->resource_id;
            }
        } else {
            att_ids[att_id_count++] = uav_dummy_target_.texture_id;
        }
    }
    const ViewRecord* ds_v = pass.has_depth_stencil ? device_.view(pass.depth_stencil.view_id) : nullptr;
    if (ds_v != nullptr && ds_v->texture_id != 0) {
        att_ids[att_id_count++] = ds_v->texture_id;
        if (ds_v->resource_id != ds_v->texture_id && ds_v->resource_id != 0) {
            att_ids[att_id_count++] = ds_v->resource_id;
        }
    } else if (pass.has_depth_stencil && pass.depth_stencil.view_id != 0) {
        diagnostics_ |= BridgeDiag::UnknownTexture;
    }
    // Pin BEFORE checking retired() so a concurrent unregister either is caught here or defers its DestroyResource.
    if (att_id_count != 0) {
        note_recorded_resources(std::span<const uint32_t>(att_ids, att_id_count));
    }
    const bool any_retired =
        att_id_count != 0 && device_.any_retired_resources(std::span<const uint32_t>(att_ids, att_id_count));
    auto is_retired_att = [&](uint32_t tex_id, uint32_t res_id) noexcept {
        return any_retired && tex_id != kGpuSwapchainTextureId &&
               (device_.retired(tex_id) || (res_id != 0 && res_id != tex_id && device_.retired(res_id)));
    };
    for (uint32_t i = 0; i < p.color_count; ++i) {
        const ViewRecord* v = color_views[i];
        const bool is_uav_dummy = color_is_dummy[i];
        if ((v == nullptr || v->texture_id == 0) && !is_uav_dummy) {
            continue;
        }
        const uint32_t tex_id = (v != nullptr && v->texture_id != 0) ? v->texture_id : uav_dummy_target_.texture_id;
        const uint32_t res_id = (v != nullptr && v->texture_id != 0) ? v->resource_id : 0u;
        if (is_retired_att(tex_id, res_id)) {
            diagnostics_ |= BridgeDiag::UnknownTexture;
            continue;
        }
        const pso::ColorAttachmentDesc& c = pass.color[i];
        GpuRenderPassColorAttachment& a = p.color[i];
        a.texture_id = tex_id;
        a.load_op = static_cast<uint8_t>(is_uav_dummy ? GpuLoadOp::Clear : static_cast<GpuLoadOp>(c.load_op));
        a.store_op = static_cast<uint8_t>(is_uav_dummy ? GpuStoreOp::Discard : static_cast<GpuStoreOp>(c.store_op));
        a.view = (v != nullptr && v->texture_id != 0) ? v->view : uav_draw_target::make_view_desc();
        for (size_t ch = 0; ch < 4; ++ch) {
            a.clear_value[ch] = is_uav_dummy ? 0.0f : canonical_finite_float(c.clear_value[ch]);
        }
        if (v != nullptr && v->texture_id != 0) {
            usage_scope_.add(v->resource_id, v->range, v->usage);
            pass_resources_.add_attachment(v->resource_id);
            if (v->texture_id != v->resource_id) {
                pass_resources_.add_attachment(v->texture_id);
            }
        }
    }
    if (ds_v != nullptr && ds_v->texture_id != 0) {
        if (is_retired_att(ds_v->texture_id, ds_v->resource_id)) {
            diagnostics_ |= BridgeDiag::UnknownTexture;
        } else {
            const pso::DepthStencilAttachmentDesc& d = pass.depth_stencil;
            GpuRenderPassDepthStencilAttachment& a = p.depth_stencil;
            const bool has_depth = pso::has_depth_aspect(d.format);
            const bool has_stencil = pso::has_stencil_aspect(d.format);
            a.texture_id = ds_v->texture_id;
            a.depth_load_op = static_cast<uint8_t>(d.depth_load_op);
            a.depth_store_op = static_cast<uint8_t>(d.depth_store_op);
            a.stencil_load_op = static_cast<uint8_t>(d.stencil_load_op);
            a.stencil_store_op = static_cast<uint8_t>(d.stencil_store_op);
            a.view = ds_v->view;
            a.depth_clear_value = std::isfinite(d.depth_clear_value)
                                      ? std::clamp(d.depth_clear_value, 0.0f, 1.0f)
                                      : 1.0f;
            a.stencil_clear_value = d.stencil_clear_value & 0xFFu;
            a.depth_read_only = (has_depth && d.depth_read_only) ? 1 : 0;
            a.stencil_read_only = (has_stencil && d.stencil_read_only) ? 1 : 0;
            if (!d.depth_read_only) {
                // A colour twin of the written subresources is behind now.
                depth_twin_.note_depth_written(ds_v->resource_id, ds_v->view.base_mip_level, ds_v->view.mip_level_count,
                                               ds_v->view.base_array_layer, ds_v->view.array_layer_count);
            }
            if (has_stencil && !d.stencil_read_only) {
                stencil_twin_.note_depth_written(ds_v->resource_id, ds_v->view.base_mip_level,
                                                 ds_v->view.mip_level_count, ds_v->view.base_array_layer,
                                                 ds_v->view.array_layer_count);
            }
            usage_scope_.add(ds_v->resource_id, ds_v->range, ds_v->usage);
            pass_resources_.add_attachment(ds_v->resource_id);
            if (ds_v->texture_id != ds_v->resource_id) {
                pass_resources_.add_attachment(ds_v->texture_id);
            }
            if (!depth_twin_flush_.empty()) {
                flush_depth_twin(ds_v->resource_id);
            }
            if (has_stencil && !stencil_twin_flush_.empty()) {
                flush_stencil_twin(ds_v->resource_id);
            }
        }
    }
    render_pass_begin_at_ = encoder_.size();
    encoder_.emit_pod(GpuOpcode::BeginRenderPass, p);
    render_pass_open_ = true;
    ++stats_.render_passes;
    invalidate_pass_bindings();
    compute_pass_valid_ = false;
}

void CommandListBridge::invalidate_pass_bindings() {
    render_groups_.clear();
    pass_vertex_buffers_ = {};
    pass_index_buffer_ = {};
}

void CommandListBridge::end_usage_scope() {
    const size_t before = usage_conflicts_.size();
    usage_scope_.find_conflicts(&usage_conflicts_);
    if (usage_conflicts_.size() != before) {
        diagnostics_ |= BridgeDiag::UsageConflict;
        stats_.usage_conflicts += usage_conflicts_.size() - before;
    }
    usage_scope_.clear();
    scoped_bind_groups_.clear();
    pass_resources_.clear();
}

// ---- Bind groups ----

GpuTextureViewDesc CommandListBridge::texture_view_desc(const d3d::ViewDescriptor& v) {
    namespace V = d3d::ViewDimension;
    GpuTextureViewDesc d{};
    const uint32_t features = device_.options().features;
    pso::WgpuTextureAspect aspect = pso::WgpuTextureAspect::All;
    TextureInfo tex{};
    const bool known = device_.texture_info(v.resource_id, &tex);
    // Views of a SampledOnly texture map the same way, so they name the format it was created with.
    const pso::FormatUsage usage = known && tex.sampled_only ? pso::FormatUsage::SampledOnly : pso::FormatUsage::Sampled;
    const bool uav = v.kind == d3d::DescriptorKind::Uav;
    if (!uav && known) {
        const bool needs_tracked_depth =
            !tex.depth_stencil &&
            (tex.format == pso::DxgiFormat::R32_TYPELESS || tex.format == pso::DxgiFormat::R16_TYPELESS);
        const bool is_depth = tex.depth_stencil || (needs_tracked_depth && device_.is_depth_texture_tracked(v.resource_id));
        const ResolvedViewFormat resolved =
            resolve_sampled_view_format(tex.format, to_dxgi(v.format), tex.sampled_only, features, is_depth);
        pso::WgpuTextureFormat fmt = resolved.format;
        // Reconcile against the host texture's actual created format (e.g. R11G11B10_FLOAT or
        // RGBA8_SNORM render targets promoted to rgba16float cannot take a rg11b10ufloat view;
        // sRGB textures lowered to their linear sibling for STORAGE_BINDING must emit an
        // explicit *-srgb view format when the guest SRV leaves format as UNKNOWN).
        if (!resolved.depth_sibling) {
            const pso::WgpuTextureFormat host_fmt = host_texture_format(tex, features);
            if (fmt == pso::WgpuTextureFormat::Undefined) {
                const pso::WgpuTextureFormat guest_fmt =
                    pso::map_texture_format(tex.format, usage, features).format;
                if (host_fmt != pso::WgpuTextureFormat::Undefined &&
                    guest_fmt != pso::WgpuTextureFormat::Undefined &&
                    guest_fmt != host_fmt &&
                    is_compatible_view_format(host_fmt, guest_fmt)) {
                    fmt = guest_fmt;
                }
            } else if (host_fmt != pso::WgpuTextureFormat::Undefined &&
                       !(host_fmt == pso::WgpuTextureFormat::R32Uint && fmt == pso::WgpuTextureFormat::Rgb9e5Ufloat) &&
                       !is_compatible_view_format(host_fmt, fmt)) {
                fmt = host_fmt;
            }
        }
        d.format = static_cast<uint8_t>(fmt);
        aspect = resolved.aspect;
    } else if (v.format != 0) {
        d.format = texture_format_code(to_dxgi(v.format), usage, features, &aspect);
    } else if (known) {
        texture_format_code(tex.format, usage, features, &aspect);  // aspect of default views
    } else {
        diagnostics_ |= BridgeDiag::UnknownTexture;
    }
    d.aspect = static_cast<uint8_t>(aspect);
    bool supported = true;
    d.dimension = static_cast<uint8_t>(to_view_dimension(v.dimension, &supported));
    if (!supported) {
        diagnostics_ |= BridgeDiag::UnsupportedViewDimension;
    }
    d.base_mip_level = v.first_mip;
    d.mip_level_count = uav ? 1 : (v.mip_levels == 0xffffu ? 0 : v.mip_levels);
    // G66 partly-held mip chains: a sampled view starts at the first held level (and at the view's
    // min-LOD clamp), so the shader never samples a level the title did not stream in.
    if (v.kind == d3d::DescriptorKind::Srv && known && (tex.resident_mip_floor != 0 || v.min_lod_clamp > 0.0f) &&
        clamp_view_to_resident_mips(tex.mip_levels, tex.resident_mip_floor, v.min_lod_clamp, &d.base_mip_level,
                                    &d.mip_level_count)) {
        ++stats_.mip_clamped_binds;
    }
    if (v.kind == d3d::DescriptorKind::Srv && known && tex.host_mip_offset != 0) {
        // The host texture was re-created at the capped size: guest level N is host level N - offset.
        shift_view_to_host_mips(tex.mip_levels, tex.host_mip_offset, &d.base_mip_level, &d.mip_level_count);
    }
    switch (v.dimension) {
    case V::Texture1D:
    case V::Texture2D:
    case V::Texture2DMs:
        d.array_layer_count = 1;
        break;
    case V::Texture1DArray:
    case V::Texture2DArray:
    case V::Texture2DMsArray:
        d.base_array_layer = v.first_array_slice;
        d.array_layer_count = v.array_size == 0xFFFFFFFFu ? 0u : v.array_size;
        break;
    case V::TextureCube:
        d.array_layer_count = 6;
        break;
    case V::TextureCubeArray:
        d.base_array_layer = v.first_array_slice;  // First2DArrayFace
        d.array_layer_count =
            (v.array_size == 0xFFFFFFFFu || v.array_size > 0xFFFFFFFFu / 6u) ? 0u : v.array_size * 6u;  // NumCubes
        break;
    default:  // default view / 3D: whole texture
        break;
    }
    if (v.kind == d3d::DescriptorKind::Srv && v.component_mapping != d3d::kDefaultShader4ComponentMapping) {
        diagnostics_ |= BridgeDiag::ComponentMappingIgnored;
    }
    return d;
}

uint32_t CommandListBridge::allocate_ring(uint32_t bytes, bool* wrapped_out) {
    bool wrapped = false;
    uint64_t lap = 0;
    const uint32_t offset = device_.allocate_root_constants(bytes, &wrapped, &lap);
    if (wrapped) {
        diagnostics_ |= BridgeDiag::RootConstantRingWrapped;
    }
    if (wrapped_out != nullptr) {
        *wrapped_out = wrapped;
    }
    if (!ring_laps_.empty() && lap != ring_laps_.hi) {
        // This recording now straddles a wrap: an offset it uploaded in the earlier lap may be
        // handed out again before the list ends, so it is not reused for unchanged values.
        for (auto& point : root_uploads_) {
            for (RootConstantUpload& upload : point) {
                upload.valid = false;
            }
        }
        for (auto& point : sliced_root_uploads_) {
            for (RootConstantUpload& upload : point) {
                upload.valid = false;
            }
        }
        sliced_root_upload_next_ = {};
        copy_params_.clear();
        ring_coalescer_.on_ring_wrap(encoder_);
    }
    ring_laps_.add(lap);
    return offset;
}

bool CommandListBridge::RootConstantUpload::matches(std::span<const uint32_t> values) const noexcept {
    if (!valid || value_count != values.size()) {
        return false;
    }
    if (value_count == 0) {
        return true;
    }
    const uint32_t* stored = value_count <= kInlineValues ? inline_values.data() : heap_values.data();
    return std::memcmp(stored, values.data(), value_count * sizeof(uint32_t)) == 0;
}

void CommandListBridge::RootConstantUpload::assign(std::span<const uint32_t> values) {
    value_count = static_cast<uint32_t>(values.size());
    if (value_count <= kInlineValues) {
        if (value_count != 0) {
            std::memcpy(inline_values.data(), values.data(), value_count * sizeof(uint32_t));
        }
        heap_values.clear();
    } else {
        heap_values.assign(values.begin(), values.end());
    }
}

uint32_t CommandListBridge::upload_root_constants(d3d::BindPoint bind_point,
                                                  uint32_t parameter_index,
                                                  uint32_t dword_offset,
                                                  bool defer_flush) {
    if (parameter_index >= d3d::kMaxRootParameters) {
        return 0;
    }
    const uint32_t bp = static_cast<uint32_t>(bind_point) & 1u;
    if (const RootConstantOverride& o = root_override_[bp][parameter_index]; o.valid) {
        return o.offset;  // the current command's slot of an ExecuteIndirect with constant arguments
    }
    const std::span<const uint32_t> full_values = root_args_.root_constants(bind_point, parameter_index);
    const std::span<const uint32_t> values =
        full_values.subspan(std::min<size_t>(dword_offset, full_values.size()));
    RootConstantUpload* upload = nullptr;
    if (dword_offset == 0) {
        upload = &root_uploads_[bp][parameter_index];
        if (upload->matches(values)) {
            return upload->offset;
        }
    } else {
        auto& slots = sliced_root_uploads_[bp];
        RootConstantUpload* empty_slot = nullptr;
        for (RootConstantUpload& cand : slots) {
            if (cand.valid && cand.parameter_index == parameter_index && cand.dword_offset == dword_offset) {
                if (cand.matches(values)) {
                    return cand.offset;
                }
                upload = &cand;
                break;
            }
            if (!cand.valid && empty_slot == nullptr) {
                empty_slot = &cand;
            }
        }
        if (upload == nullptr) {
            if (empty_slot != nullptr) {
                upload = empty_slot;
            } else {
                const uint32_t victim = sliced_root_upload_next_[bp]++ % kSlicedRootUploadSlots;
                upload = &slots[victim];
            }
        }
    }
    const uint32_t buffer_id = device_.ensure_root_constant_ring(encoder_);
    // The whole 256-byte ring slot is written (zero past the values): it is what the binding
    // covers (see the RootConstants case of to_bind_entry).
    const uint32_t bytes = align_up(std::max<uint32_t>(static_cast<uint32_t>(values.size()) * 4u, 1u),
                                    kRootConstantAlignment);
    const uint32_t words = bytes / 4u;
    bool wrote = false;
    uint32_t offset = 0u;
    auto alloc_fn = [this](uint32_t n) { return allocate_ring(n); };
    if (words <= 64u) {
        uint32_t stack_data[64] = {};
        if (!values.empty()) {
            std::memcpy(stack_data, values.data(), values.size() * sizeof(uint32_t));
        }
        offset = ring_coalescer_.upload(encoder_, buffer_id, stack_data, bytes, alloc_fn, defer_flush, &wrote);
    } else {
        std::vector<uint32_t> data(words, 0u);
        std::copy(values.begin(), values.end(), data.begin());
        offset = ring_coalescer_.upload(encoder_, buffer_id, data.data(), bytes, alloc_fn, defer_flush, &wrote);
    }
    upload->assign(values);
    upload->offset = offset;
    upload->parameter_index = parameter_index;
    upload->dword_offset = dword_offset;
    upload->valid = true;
    if (wrote) {
        ++stats_.root_constant_uploads;
    }
    return offset;
}

uint64_t CommandListBridge::shader_hash_for_visibility(d3d::BindPoint bind_point,
                                                       uint32_t visibility) const noexcept {
    const uint64_t cs = compute_pso_ != nullptr ? compute_pso_->key_.cs_shader : 0ull;
    const uint64_t ps = graphics_pso_ != nullptr ? graphics_pso_->pso().translation().base.ps_shader : 0ull;
    const uint64_t vs = graphics_pso_ != nullptr ? graphics_pso_->pso().translation().base.vs_shader : 0ull;
    return resolve_stage_shader_hash(visibility, bind_point == d3d::BindPoint::Compute, active_compute_shader_, cs, ps,
                                     vs);
}

bool CommandListBridge::emit_bind_group(d3d::BindPoint bind_point,
                                        const StateBridgeDevice::GroupLayoutRecord& group,
                                        d3d::CachedBindGroup* cached,
                                        const StateBridgeDevice::SharedBindGroupPlans& plans,
                                        size_t plan_index) {
    if (cached->entries.size() != group.entries.size()) {
        diagnostics_ |= BridgeDiag::BindGroupBuildFailed;
        return false;
    }
    const d3d::BindGroupPlan* plan =
        (plans != nullptr && plan_index < plans->size()) ? &(*plans)[plan_index] : nullptr;
    std::vector<GpuBindGroupEntry2>& entries = scratch_gpu_entries_;
    const uint64_t sh_hash = shader_hash_for_visibility(bind_point, 0u);
    gpu_entries(group, *cached, encoder_, &entries, sh_hash, static_cast<uint32_t>(plan_index));
    cached->dynamic_offsets = pending_dyn_.offsets;
    cached->relocations = pending_relocations_;
    cached->relocation_epoch =
        (device_.options().relocation_epoch ? device_.options().relocation_epoch() : 0ull) ^
        (device_.storage_home_reloc().epoch() * 0x9e3779b97f4a7c15ull);
    cached->retire_epoch = device_.retire_epoch();
    cached->had_unknown_texture = pending_unknown_texture_;
    cached->residency_epoch = device_.residency_epoch();
    cached->residency_key = residency_key(*cached);
    cached->view_ids = pending_view_ids_;
    cached->null_write_entries = pending_null_writes_;
    bind_groups_.note_group_bridge_ids(*cached);
    const uint32_t flags =
        (group.header.flags & GpuLayoutFlags::BindingArrays) != 0 ? GpuBindGroupFlags::BindingArrays : 0u;
    const uint32_t entry_bytes = static_cast<uint32_t>(entries.size() * sizeof(GpuBindGroupEntry2));
    // #663: the same GPU content as a live (or warm-pooled) group: bind that one instead of creating another.
    const bool share = device_.options().share_bind_groups && pending_redirects_.empty() && !entries.empty();
    uint64_t content = 0;
    if (share) {
        content = hash_combine64(hash_combine64(splitmix64(group.id), flags), fnv1a_hash64(entries.data(), entry_bytes));
        if (device_.is_device_shared_mode()) {
            // #2419: device_shared_by_content_ keys on exact (layout_id, flags, GpuBindGroupEntry2)
            // and invalidates warm entries on buffer retire, so relocation-home bind groups are safe
            // to warm-pool once resolved (keep allow_warm false only while pending_relocations_ exist).
            const bool allow_warm = !pending_dyn_.has_static_relocation;
            bool was_shared = false;
            bool was_pinned = false;
            const uint32_t id = device_.create_or_acquire_shared_bind_group(
                content, group.id, flags, entries, allow_warm, &was_shared, encoder_,
                /*skip_budget_touch=*/true, &was_pinned);
            if (was_pinned) {
                note_prepinned_budget_bind_group_locked(id);
            }
            bind_groups_.set_gpu_id(*cached, id);
            if (was_shared) {
                ++stats_.bind_groups_shared;
            } else {
                ++stats_.bind_groups_created;
                if (bind_group_create_log::enabled()) [[unlikely]] {
                    note_created_entries(group, entries, plan);
                }
                stats_.bind_groups_memory_created += cached->from_memory ? 1u : 0u;
            }
            if (cached->from_memory && plan != nullptr) {
                note_memory_group(group, plans, plan_index, *cached, kNoPacket, &entries);
            }
            return true;
        }
        if (const auto it = shared_by_content_.find(content); it != shared_by_content_.end()) {
            const auto sit = shared_groups_.find(it->second);
            if (sit != shared_groups_.end() && sit->second.layout_id == group.id && sit->second.flags == flags &&
                sit->second.entries.size() == entries.size() &&
                std::memcmp(sit->second.entries.data(), entries.data(), entry_bytes) == 0) {
                ++sit->second.refs;
                bind_groups_.set_gpu_id(*cached, it->second);
                ++stats_.bind_groups_shared;
                if (cached->from_memory && plan != nullptr) {
                    note_memory_group(group, plans, plan_index, *cached, kNoPacket, &entries);
                }
                return true;
            }
        }
    }
    GpuCreateBindGroup2Payload header{};
    header.id = device_.allocate_id();
    header.layout_id = group.id;
    header.entry_count = static_cast<uint32_t>(entries.size());
    header.flags = flags;
    encoder_.emit_packet(GpuOpcode::CreateBindGroup2, &header, sizeof(header), entries.data(), entry_bytes);
    bind_groups_.set_gpu_id(*cached, header.id);
    track_and_pin_budget_bind_group_locked(header.id);
    ++stats_.bind_groups_created;
    if (share) {
        SharedBindGroup& s = shared_groups_[header.id];
        s.hash = content;
        s.refs = 1;
        s.layout_id = group.id;
        s.flags = flags;
        s.entries.assign(entries.begin(), entries.end());
        shared_by_content_[content] = header.id;
    }
    if (bind_group_create_log::enabled() || !device_.options().share_bind_groups) [[unlikely]] {
        note_created_entries(group, entries, plan);
    }
    stats_.bind_groups_memory_created += cached->from_memory ? 1u : 0u;
    if (!pending_redirects_.empty()) {
        stats_.storage_views_converted += pending_redirects_.size();
        note_redirect_ids(pending_redirects_);
        redirects_[header.id] = std::move(pending_redirects_);
        cl_hot_.note_redirects_changed();
        pending_redirects_.clear();
    }
    if (cached->from_memory && plan != nullptr) {
        note_memory_group(group, plans, plan_index, *cached, encoder_.size() - entry_bytes, &entries);
    }
    return true;
}

namespace {

// bind_group_create_log: how the created group differs from the previous one of its layout.
uint32_t created_entries_diff(bool first, const std::vector<GpuBindGroupEntry2>& prev,
                              const std::vector<GpuBindGroupEntry2>& cur, const d3d::BindGroupPlan* plan,
                              std::span<const d3d::CachedBindGroup::Relocation> relocations) {
    using bind_group_create_log::Source;
    std::vector<Source> sources(cur.size(), Source::Other);
    for (size_t i = 0; plan != nullptr && i < cur.size() && i < plan->entries().size(); ++i) {
        const d3d::PlanSource s = plan->entries()[i].source;
        sources[i] = s == d3d::PlanSource::RootDescriptor ? Source::Root
                     : s == d3d::PlanSource::DescriptorTable ? Source::Table
                     : s == d3d::PlanSource::HeapIndexed ? Source::Heap
                                                          : Source::Other;
    }
    for (const d3d::CachedBindGroup::Relocation& r : relocations) {
        if (r.entry < sources.size()) {
            sources[r.entry] = static_cast<Source>(static_cast<uint8_t>(sources[r.entry]) |
                                                   static_cast<uint8_t>(Source::kRelocated));
        }
    }
    return bind_group_create_log::diff_entries(first, prev, cur, sources);
}

}  // namespace

void CommandListBridge::note_created_entries(const StateBridgeDevice::GroupLayoutRecord& group,
                                             const std::vector<GpuBindGroupEntry2>& entries,
                                             const d3d::BindGroupPlan* plan) {
    if (!bind_group_create_log::enabled() && device_.options().share_bind_groups) [[likely]] {
        return;
    }
    // Same as comparing the entries with the previous group's: equal digests with buffer offsets
    // zeroed are offsets-only (or the same group, when no buffer offset moved either).
    std::vector<uint64_t>& offsets = created_offsets_scratch_;
    offsets.clear();
    uint64_t hash = 0x9e3779b97f4a7c15ull ^ entries.size();
    for (const GpuBindGroupEntry2& e : entries) {
        GpuBindGroupEntry2 z = e;
        if (e.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer)) {
            offsets.push_back(e.offset);
            z.offset = 0;
        }
        hash = hash_combine64(hash, fnv1a_hash64(&z, sizeof(z)));
    }
    CreatedEntriesDigest& prev = last_created_entries_[group.id];
    if (prev.count == entries.size() && !entries.empty() && prev.hash == hash &&
        prev.buffer_offsets.size() == offsets.size()) {
        bool same = true, root_only = true;
        size_t k = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].resource_type != static_cast<uint32_t>(GpuBindResourceType::Buffer)) {
                continue;
            }
            if (prev.buffer_offsets[k] != offsets[k]) {
                same = false;
                if (plan == nullptr || i >= plan->entries().size() ||
                    plan->entries()[i].source != d3d::PlanSource::RootDescriptor) {
                    root_only = false;
                }
            }
            ++k;
        }
        if (same) {
            ++stats_.bind_groups_same_as_prev;
        } else {
            ++stats_.bind_groups_offsets_only;
            stats_.bind_groups_offsets_only_root += root_only ? 1u : 0u;
        }
    }
    if (bind_group_create_log::enabled()) [[unlikely]] {
        uint64_t rangeless = 0x9e3779b97f4a7c15ull ^ entries.size();
        for (GpuBindGroupEntry2 z : entries) {
            if (z.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer)) {
                z.offset = z.size = 0;
            }
            rangeless = hash_combine64(rangeless, fnv1a_hash64(&z, sizeof(z)));
        }
        bind_group_create_log::note_create(
            created_entries_diff(prev.entries.empty(), prev.entries, entries, plan, pending_relocations_),
            hash_combine64(splitmix64(group.id),
                           fnv1a_hash64(entries.data(), entries.size() * sizeof(GpuBindGroupEntry2))),
            hash_combine64(splitmix64(group.id), hash) | 1u, hash_combine64(splitmix64(group.id), rangeless) | 1u,
            bind_group_create_log::aligned_offsetless_hash(entries, splitmix64(group.id)));
        prev.entries.assign(entries.begin(), entries.end());
    }
    prev.count = entries.size();
    prev.hash = hash;
    prev.buffer_offsets.assign(offsets.begin(), offsets.end());
}

bool CommandListBridge::release_bind_group_locked(uint32_t id, bool allow_warm_park,
                                                  std::vector<uint32_t>* warm_evicted,
                                                  bool count_budget_evict) {
    if (device_.is_device_shared_mode()) {
        return device_.release_shared_bind_group(id, allow_warm_park, warm_evicted, count_budget_evict);
    }
    const auto it = shared_groups_.find(id);
    if (it == shared_groups_.end()) {
        return true;
    }
    if (--it->second.refs != 0) {
        return false;
    }
    if (const auto c = shared_by_content_.find(it->second.hash); c != shared_by_content_.end() && c->second == id) {
        shared_by_content_.erase(c);
    }
    shared_groups_.erase(it);
    return true;
}

bool CommandListBridge::binds_retired(d3d::CachedBindGroup* cached) const {
    const uint64_t epoch = device_.retire_epoch();
    if (epoch == cached->retire_epoch) {
        return false;
    }
    uint32_t stack_ids[32];
    size_t count = 0;
    for (const d3d::BindGroupEntry& e : cached->entries) {
        if ((e.kind == d3d::BindResourceKind::TextureView || e.kind == d3d::BindResourceKind::Buffer) &&
            e.resource_id != 0) {
            if (count < std::size(stack_ids)) {
                stack_ids[count++] = e.resource_id;
            } else {
                if (device_.any_retired_resources(std::span<const uint32_t>(stack_ids, count))) {
                    return true;
                }
                count = 0;
                stack_ids[count++] = e.resource_id;
            }
        }
    }
    if (count != 0 && device_.any_retired_resources(std::span<const uint32_t>(stack_ids, count))) {
        return true;
    }
    cached->retire_epoch = epoch;
    return false;
}

uint64_t CommandListBridge::residency_key(const d3d::CachedBindGroup& cached) const {
    uint64_t h = 0xcbf29ce484222325ull;
    if (!device_.has_any_mip_offset_or_floor()) [[likely]] {
        return h;
    }
    for (const d3d::BindGroupEntry& e : cached.entries) {
        if (e.kind != d3d::BindResourceKind::TextureView || e.resource_id == 0 ||
            e.view.kind != d3d::DescriptorKind::Srv) {
            continue;
        }
        TextureInfo tex{};
        if (!device_.texture_info(e.resource_id, &tex) || (tex.resident_mip_floor == 0 && tex.host_mip_offset == 0)) {
            continue;
        }
        h = (h ^ e.resource_id) * 0x100000001b3ull;
        h = (h ^ tex.resident_mip_floor) * 0x100000001b3ull;
        h = (h ^ (uint64_t{tex.host_mip_offset} + 0x9e3779b9ull)) * 0x100000001b3ull;
    }
    return h;
}

bool CommandListBridge::residency_changed(d3d::CachedBindGroup* cached) const {
    const uint64_t epoch = device_.residency_epoch();
    if (epoch == cached->residency_epoch) {
        return false;
    }
    if (residency_key(*cached) != cached->residency_key) {
        return true;  // emit_bind_group records the new epoch and key
    }
    cached->residency_epoch = epoch;
    return false;
}

bool CommandListBridge::relocations_moved(d3d::CachedBindGroup* cached) {
    const BridgeOptions& options = device_.options();
    if (cached->relocations.empty()) {
        return false;
    }
    auto& pool = device_.storage_home_reloc();
    if (!options.relocation_epoch && pool.epoch() == 0u && pool.live_count() == 0u) {
        return false;
    }
    const uint64_t epoch = (options.relocation_epoch ? options.relocation_epoch() : 0ull) ^
                           (pool.epoch() * 0x9e3779b97f4a7c15ull);
    if (epoch == cached->relocation_epoch) {
        return false;
    }
    // Resolve each relocation again (a hit also marks the home used, so the LRU keeps it).
    bool moved = false;
    for (const d3d::CachedBindGroup::Relocation& r : cached->relocations) {
        if (r.storage && r.va == 0ull) {
            if (r.entry >= cached->entries.size() ||
                !pool.still_valid(r.buffer_id, cached->entries[r.entry].resource_id,
                                  cached->entries[r.entry].offset, r.size)) {
                moved = true;
                break;
            }
            continue;
        }
        uint32_t id = 0;
        uint64_t offset = 0;
        const bool ok = r.storage ? options.relocate_storage && options.relocate_storage(r.va, r.size, &id, &offset)
                                  : options.relocate_uniform &&
                                        options.relocate_uniform(r.va, r.size, r.binding_size, &id, &offset);
        if (!ok || id != r.buffer_id || offset != r.offset) {
            moved = true;
            break;
        }
    }
    if (!moved) {
        cached->relocation_epoch = (options.relocation_epoch ? options.relocation_epoch() : 0ull) ^
                                   (pool.epoch() * 0x9e3779b97f4a7c15ull);
    }
    return moved;
}

size_t CommandListBridge::note_memory_group(const StateBridgeDevice::GroupLayoutRecord& group,
                                            const StateBridgeDevice::SharedBindGroupPlans& plans,
                                            size_t plan_index,
                                            const d3d::CachedBindGroup& cached,
                                            size_t entries_offset, const std::vector<GpuBindGroupEntry2>* entries) {
    const bool log_entries = entries != nullptr && bind_group_create_log::enabled();
    // One per cache entry and gpu id (a shared gpu id has one per entry naming it, #663).
    const auto rit = redirects_.find(cached.gpu_id);
    const uint64_t ident = hash_combine64(cached.key_hash, cached.gpu_id);
    if (const auto it = memory_group_index_.find(ident); it != memory_group_index_.end()) {
        MemoryBindGroup& m = memory_groups_[it->second];
        if (entries_offset != kNoPacket) {
            m.entries_offset = entries_offset;
            m.built = cached;
            if (log_entries) {
                m.logged_entries = *entries;
            }
            note_memory_group_ids(m.built);
            // Keep the home list in step with the entries (binds_home stays as it was).
            std::vector<std::pair<uint32_t, uint64_t>> homes;
            m.binds_home = binds_relocation_home(m.built, &homes) || m.binds_home;
            m.homes = std::move(homes);
            if (rit != redirects_.end()) {
                m.recorded_redirects = rit->second;
                for (const StorageRedirect& r : m.recorded_redirects) {
                    memory_filter_.set(r.texture, false);
                    memory_filter_.set(r.intermediate, false);
                }
            } else {
                m.recorded_redirects.clear();
            }
        }
        if (entries != nullptr) {
            m.dyn.static_entries = *entries;
            m.dyn.root_const_dyn_mask = pending_dyn_.root_const_mask;
        }
        return last_memory_group_ = it->second;
    }
    note_memory_group_ids(cached);
    MemoryBindGroup m{entries_offset, &group, plans, plan_index, cached};
    m.binds_home = binds_relocation_home(cached, &m.homes);
    m.relocation_epoch = cached.relocation_epoch;
    m.key_hash = cached.key_hash;
    if (entries != nullptr) {
        m.dyn.static_entries = *entries;
        m.dyn.root_const_dyn_mask = pending_dyn_.root_const_mask;
    } else if (const auto sit = shared_groups_.find(cached.gpu_id); sit != shared_groups_.end()) {
        m.dyn.static_entries = sit->second.entries;
    }
    if (log_entries) {
        m.logged_entries = *entries;
    }
    m.shader_hash = shader_hash_for_visibility(
        compute_pass_valid_ ? d3d::BindPoint::Compute : d3d::BindPoint::Graphics, 0u);
    if (rit != redirects_.end()) {
        m.recorded_redirects = rit->second;
        for (const StorageRedirect& r : m.recorded_redirects) {
            memory_filter_.set(r.texture, false);
            memory_filter_.set(r.intermediate, false);
        }
    }
    memory_groups_.push_back(std::move(m));
    memory_group_index_.emplace(ident, memory_groups_.size() - 1);
    ++stats_.memory_bind_groups;
    return last_memory_group_ = memory_groups_.size() - 1;
}

bool CommandListBridge::binds_relocation_home(const d3d::CachedBindGroup& cached,
                                              std::vector<std::pair<uint32_t, uint64_t>>* homes) const {
    const BridgeOptions& options = device_.options();
    if (homes != nullptr) {
        homes->clear();
    }
    if (!options.relocation_home) {
        return false;
    }
    bool any = false;
    for (const d3d::BindGroupEntry& e : cached.entries) {
        if (e.kind == d3d::BindResourceKind::Buffer && e.resource_id != 0 && options.relocation_home(e.resource_id)) {
            any = true;
            if (homes == nullptr) {
                break;
            }
            homes->emplace_back(e.resource_id, e.offset);
        }
    }
    return any;
}

bool CommandListBridge::slot_trace_wanted() {
    const BridgeOptions& options = device_.options();
    if (options.slot_trace_keys.empty() || graphics_pso_ == nullptr || !device_.module_pack_key_) {
        return false;
    }
    const uint64_t vs = device_.module_pack_key_(graphics_pso_->vs_module_id_);
    const uint64_t fs = graphics_pso_->fs_module_id_ != 0 ? device_.module_pack_key_(graphics_pso_->fs_module_id_) : 0;
    uint64_t key = 0;
    for (const uint64_t k : options.slot_trace_keys) {
        if (k != 0 && (k == vs || k == fs)) {
            key = k;
        }
    }
    if (key == 0) {
        return false;
    }
    // The present window: the listed present or the one before it (the frame drawn up to it); and,
    // as the scene may start before or after them, every 100th present window from the pipeline's
    // first draw on (at most 8).
    const uint64_t now = options.present_count ? options.present_count() : 0;
    uint64_t window = now / 100 * 100;
    for (const uint64_t p : options.slot_trace_presents) {
        if (now + 1 == p || now == p) {
            window = p | (uint64_t{1} << 63);
        }
    }
    constexpr uint32_t kDrawsPerWindow = 3;
    constexpr size_t kWindows = 8;
    std::lock_guard lock(device_.slot_trace_mutex_);
    const auto it = device_.slot_trace_taken_.find({key, window});
    if (it == device_.slot_trace_taken_.end() && (window >> 63) == 0 && device_.slot_trace_taken_.size() >= kWindows) {
        return false;
    }
    return device_.slot_trace_taken_[{key, window}]++ < kDrawsPerWindow;
}

namespace {

const char* range_name(d3d::DescriptorRangeType r) {
    switch (r) {
    case d3d::DescriptorRangeType::Cbv: return "cbv";
    case d3d::DescriptorRangeType::Srv: return "srv";
    case d3d::DescriptorRangeType::Uav: return "uav";
    case d3d::DescriptorRangeType::Sampler: return "sampler";
    }
    return "?";
}

const char* slot_content_name(gfx10::SlotContent c) {
    switch (c) {
    case gfx10::SlotContent::Zero: return "zero";
    case gfx10::SlotContent::Buffer: return "buffer";
    case gfx10::SlotContent::Image: return "image";
    case gfx10::SlotContent::Unknown: break;
    }
    return "unknown";
}

// The first user SGPR of root parameter `index` (graphics user data from s8, as the reflection join).
uint32_t parameter_user_sgpr(const d3d::RootSignatureDesc& rs, uint32_t index) {
    uint32_t sgpr = kGraphicsUserDataBase;
    for (uint32_t i = 0; i < index && i < rs.parameters.size(); ++i) {
        const d3d::RootParameterDesc& p = rs.parameters[i];
        sgpr += p.parameter_type == d3d::RootParameterType::DescriptorTable  ? 1u
                : p.parameter_type == d3d::RootParameterType::Constants32Bit ? p.num_32bit_values
                                                                              : 2u;
    }
    return sgpr;
}

// Whether a range of table `p` declares descriptor `slot` (D3D12 numbering, as table_slot_register).
bool table_declares_slot(const d3d::RootParameterDesc& p, uint32_t slot, d3d::DescriptorRangeType* cls) {
    uint64_t next = 0;
    for (const d3d::DescriptorRangeDesc& r : p.ranges) {
        const uint64_t start = r.offset_in_descriptors_from_table_start == d3d::kDescriptorRangeOffsetAppend
                                   ? next
                                   : r.offset_in_descriptors_from_table_start;
        const bool unbounded = r.num_descriptors == d3d::kUnboundedDescriptorCount;
        if (slot >= start && (unbounded || slot < start + r.num_descriptors)) {
            *cls = r.range_type;
            return true;
        }
        next = unbounded ? UINT64_MAX / 2 : start + r.num_descriptors;
    }
    return false;
}

uint32_t nonzero_dwords(const std::vector<uint8_t>& bytes) {
    uint32_t n = 0;
    for (size_t i = 0; i + 4 <= bytes.size(); i += 4) {
        uint32_t w = 0;
        std::memcpy(&w, bytes.data() + i, 4);
        n += w != 0 ? 1u : 0u;
    }
    return n;
}

}  // namespace

void CommandListBridge::trace_slots(d3d::BindPoint bind_point, size_t group, const d3d::BindGroupPlan& plan,
                                    const d3d::CachedBindGroup& built) {
    const d3d::DescriptorSlotSource* source = device_.options().slot_source;
    const d3d::RootSignature* signature = root_args_.root_signature(bind_point);
    if (signature == nullptr) {
        return;
    }
    const d3d::RootSignatureDesc& rs = signature->desc();
    const uint64_t present = device_.options().present_count ? device_.options().present_count() : 0;
    char buf[512];
    std::snprintf(buf, sizeof buf, "[slot-trace] present %llu vs 0x%016llx fs 0x%016llx group %zu bind group %u:\n",
                  static_cast<unsigned long long>(present),
                  static_cast<unsigned long long>(device_.module_pack_key_(graphics_pso_->vs_module_id_)),
                  static_cast<unsigned long long>(graphics_pso_->fs_module_id_ != 0
                                                      ? device_.module_pack_key_(graphics_pso_->fs_module_id_)
                                                      : 0),
                  group, built.gpu_id);
    std::string out = buf;
    for (const d3d::PlanEntry& p : plan.entries()) {
        const d3d::BindGroupEntry* e = nullptr;
        for (const d3d::BindGroupEntry& be : built.entries) {
            if (be.binding == p.binding) {
                e = &be;
            }
        }
        static constexpr const char* kSource[] = {"unresolved", "table", "root-descriptor", "root-constants",
                                                  "static-sampler", "heap-indexed", "inline-sampler"};
        std::snprintf(buf, sizeof buf, "  b%u %s %s", p.binding, range_name(p.register_class),
                      kSource[static_cast<uint32_t>(p.source) % 7u]);
        out += buf;
        if (p.source == d3d::PlanSource::DescriptorTable && p.root_parameter_index < rs.parameters.size()) {
            const d3d::RootArgument& arg = root_args_.argument(bind_point, p.root_parameter_index);
            d3d::DescriptorRangeType declared_cls = p.register_class;
            const bool declared =
                table_declares_slot(rs.parameters[p.root_parameter_index], p.table_offset, &declared_cls);
            std::snprintf(buf, sizeof buf, " param %u (s%u) slot %u (+%u)%s%s", p.root_parameter_index,
                          parameter_user_sgpr(rs, p.root_parameter_index), p.table_offset,
                          p.table_offset * kTableSlotBytes, declared ? "" : " outside-rs",
                          declared && declared_cls != p.register_class ? " declared-as-other-class" : "");
            out += buf;
            if (!arg.is_set || arg.heap == nullptr) {
                out += " table unset";
            } else {
                const uint64_t index = uint64_t{arg.base_index} + p.table_offset;
                std::snprintf(buf, sizeof buf, " table base 0x%llx heap %s index %llu/%u",
                              static_cast<unsigned long long>(arg.heap->gpu_handle(arg.base_index).ptr),
                              source != nullptr && source->reads(*arg.heap) ? "memory" : "records",
                              static_cast<unsigned long long>(index), arg.heap->capacity());
                out += buf;
                std::vector<uint8_t> words;
                if (index >= arg.heap->capacity()) {
                    out += " past-heap";
                } else if (source == nullptr || !source->snapshot(*arg.heap, static_cast<uint32_t>(index), 1, &words) ||
                           words.size() < kViewSlotBytes) {
                    out += " unreadable";
                } else {
                    uint32_t w[kViewSlotBytes / 4] = {};
                    std::memcpy(w, words.data(), kViewSlotBytes);
                    const gfx10::SlotContent content = gfx10::classify_slot(w);
                    out += std::string(" words ") + slot_content_name(content);
                    for (int i = 0; i < 8; ++i) {
                        std::snprintf(buf, sizeof buf, "%s%08x", i == 0 ? " [" : " ", w[i]);
                        out += buf;
                    }
                    out += "]";
                    SlotTrace t;
                    t.heap = arg.heap;
                    t.index = static_cast<uint32_t>(index);
                    t.binding = p.binding;
                    t.words = words;
                    if (content == gfx10::SlotContent::Buffer) {
                        const gfx10::BufferResource b = gfx10::decode_buffer(w);
                        std::snprintf(buf, sizeof buf, " base 0x%llx records %u stride %u",
                                      static_cast<unsigned long long>(b.base), b.num_records, b.stride);
                        out += buf;
                        d3d::GpuVaResolution res;
                        if (device_.resolve_gpu_va(b.base, &res)) {
                            std::snprintf(buf, sizeof buf, " in res %u +%llu of %llu", res.resource_id,
                                          static_cast<unsigned long long>(res.offset),
                                          static_cast<unsigned long long>(res.resource_size));
                            out += buf;
                        } else {
                            out += " in no resource";
                        }
                        if (p.register_class == d3d::DescriptorRangeType::Cbv && b.base != 0) {
                            t.cb_va = b.base;
                            t.cb_bytes.resize(256);
                            if (source->read_gpu_memory(b.base, t.cb_bytes.data(), t.cb_bytes.size())) {
                                std::snprintf(buf, sizeof buf, " contents %u/64 dwords non-zero",
                                              nonzero_dwords(t.cb_bytes));
                                out += buf;
                            } else {
                                t.cb_bytes.clear();
                                out += " contents unreadable";
                            }
                        }
                    } else if (content == gfx10::SlotContent::Image) {
                        const gfx10::ImageResource img = gfx10::decode_image(w);
                        std::snprintf(buf, sizeof buf, " base 0x%llx %ux%u", static_cast<unsigned long long>(img.base),
                                      img.width, img.height);
                        out += buf;
                    }
                    d3d::ViewDescriptor v;
                    out += std::string(" decode: ") +
                           decode_status_name(decode_view_words(device_, w, p.register_class, &v));
                    if (slot_traces_.size() < 256) {
                        slot_traces_.push_back(std::move(t));
                    }
                }
            }
        } else if (p.source == d3d::PlanSource::RootDescriptor) {
            const d3d::RootArgument& arg = root_args_.argument(bind_point, p.root_parameter_index);
            std::snprintf(buf, sizeof buf, " param %u (s%u) va 0x%llx", p.root_parameter_index,
                          parameter_user_sgpr(rs, p.root_parameter_index),
                          static_cast<unsigned long long>(arg.gpu_address));
            out += buf;
        } else if (p.source == d3d::PlanSource::HeapIndexed) {
            std::snprintf(buf, sizeof buf, " param %u shift %u", p.root_parameter_index, p.heap_shift);
            out += buf;
        }
        if (e == nullptr) {
            out += " -> (no entry)\n";
        } else {
            std::snprintf(buf, sizeof buf, " -> %s res %u +%llu size %llu\n",
                          bind_resource_kind_name(e->kind), e->resource_id,
                          static_cast<unsigned long long>(e->offset), static_cast<unsigned long long>(e->size));
            out += buf;
        }
    }
    std::fputs(out.c_str(), stderr);
}

void CommandListBridge::trace_slots_at_execute() {
    if (slot_traces_.empty()) {
        return;
    }
    const d3d::DescriptorSlotSource* source = device_.options().slot_source;
    const uint64_t present = device_.options().present_count ? device_.options().present_count() : 0;
    std::string out = "[slot-trace] at ExecuteCommandLists, present " + std::to_string(present) + ":";
    char buf[160];
    for (const SlotTrace& t : slot_traces_) {
        std::vector<uint8_t> words;
        const bool read = source != nullptr && source->snapshot(*t.heap, t.index, 1, &words);
        std::snprintf(buf, sizeof buf, " b%u slot %u %s", t.binding, t.index,
                      !read ? "unreadable" : words == t.words ? "same" : "changed");
        out += buf;
        if (t.cb_va != 0 && !t.cb_bytes.empty()) {
            std::vector<uint8_t> bytes(t.cb_bytes.size());
            if (source->read_gpu_memory(t.cb_va, bytes.data(), bytes.size())) {
                std::snprintf(buf, sizeof buf, " (contents %s, %u/64 non-zero)",
                              bytes == t.cb_bytes ? "same" : "changed", nonzero_dwords(bytes));
                out += buf;
            }
        }
    }
    out += "\n";
    std::fputs(out.c_str(), stderr);
    slot_traces_.clear();
}

uint32_t CommandListBridge::refresh_memory_bind_groups(CommandEncoder& prelude) {
    ++executions_;
    pin_in_frame_until_submitted();
    trace_slots_at_execute();
    const d3d::DescriptorSlotSource* source = device_.options().slot_source;
    if (source == nullptr) {
        return 0;
    }
    std::lock_guard lock(cache_mutex_);
    drain_invalidations_locked();
    if (memory_groups_.empty()) {
        return 0;
    }
    const BridgeOptions& options = device_.options();
    // Read before any slot is decoded: a home handed to another range meanwhile is seen next time.
    const uint64_t relocation_epoch = options.relocation_epoch ? options.relocation_epoch() : 0;
    const uint64_t cur_retire_epoch = device_.retire_epoch();
    RecordingTextureSyncDedup execute_tex_sync_dedup;
    uint32_t refreshed = 0;
    // #663: the slot windows of every group read up front in one batch (one guest memory lock
    // acquisition for the list instead of one per window); each refresh below takes its own.
    // #2419: per thread, not per list (a list's high-water windows stayed allocated with every list).
    thread_local d3d::SlotWindowBatch slot_batch;
    thread_local std::vector<std::pair<size_t, size_t>> slot_spans;
    slot_batch.clear();
    slot_spans.clear();
    for (const MemoryBindGroup& m : memory_groups_) {
        const size_t begin = slot_batch.reads.size();
        d3d::list_table_reads(device_.heaps(), *source, (*m.plans)[m.plan_index], m.built, &slot_batch);
        slot_spans.emplace_back(begin, slot_batch.reads.size());
    }
    source->snapshot_batch(&slot_batch);
    // #663: gpu ids named by several of this list's entries (a shared group): sorted, one per entry.
    std::vector<uint32_t>& member_ids = refresh_member_ids_;
    member_ids.clear();
    if (!shared_groups_.empty()) {
        for (const MemoryBindGroup& m : memory_groups_) {
            member_ids.push_back(m.built.gpu_id);
        }
        std::sort(member_ids.begin(), member_ids.end());
    }
    size_t group_index = 0;
    for (MemoryBindGroup& m : memory_groups_) {
        const std::pair<size_t, size_t> span = slot_spans[group_index++];
        // #663: a home bound straight from descriptor memory may have been handed to another range
        // since these entries were resolved (unchanged slot words do not show it): resolve again.
        bool force_rebuild = m.invalidated;
        if (!force_rebuild && m.binds_home && m.relocation_epoch != relocation_epoch) {
            // Only a home this group binds being handed on (or evicted) since its epoch changes what
            // its unchanged slot words resolve to; other ranges' evictions leave it as built.
            force_rebuild = !options.storage_homes_unmoved ||
                            !options.storage_homes_unmoved(m.homes.data(), m.homes.size(), m.relocation_epoch);
        }
        if (!force_rebuild && (m.built.had_unknown_texture || m.built.retire_epoch != cur_retire_epoch)) {
            ++stats_.memory_refresh_retire_scans;
            TextureInfo tmp{};
            bool any_unknown = false;
            for (const d3d::BindGroupEntry& e : m.built.entries) {
                if (e.kind == d3d::BindResourceKind::TextureView && e.resource_id != 0 &&
                    !device_.texture_info(e.resource_id, &tmp)) {
                    force_rebuild = true;
                    any_unknown = true;
                    break;
                }
            }
            if (!any_unknown) {
                m.built.retire_epoch = cur_retire_epoch;
                m.built.had_unknown_texture = false;
            }
        }
        bool changed = false;
        {
            BuildingBridgeGuard guard(this);
            changed = d3d::refresh_table_entries(device_.heaps(), *source, (*m.plans)[m.plan_index],
                                                 &StateBridgeDevice::gpu_va_trampoline, &device_, &m.built,
                                                 force_rebuild, &slot_batch, span.first, span.second);
        }
        m.relocation_epoch = relocation_epoch;
        if (changed) {
            const bool was_invalidated = m.invalidated;
            m.invalidated = false;
            m.binds_home = binds_relocation_home(m.built, &m.homes);
            std::vector<GpuBindGroupEntry2>& entries = scratch_gpu_entries_;
            gpu_entries(*m.group, m.built, prelude, &entries, m.shader_hash, static_cast<uint32_t>(m.plan_index));
            m.built.dynamic_offsets = pending_dyn_.offsets;
            m.built.view_ids = pending_view_ids_;
            m.built.null_write_entries = pending_null_writes_;
            m.built.retire_epoch = cur_retire_epoch;
            m.built.had_unknown_texture = pending_unknown_texture_;
            note_memory_group_ids(m.built);
            // The conversions were recorded with the dispatches: a redirect the recording did not
            // make has none, so that binding is bound null as before (#482). Preserve redirects
            // already recorded on this memory group even if an unrelated resource retirement or
            // cache eviction removed `m.built.gpu_id` from `redirects_`.
            const auto recorded = redirects_.find(m.built.gpu_id);
            const std::vector<StorageRedirect>& known_redirects =
                recorded != redirects_.end() ? recorded->second : m.recorded_redirects;
            const bool has_recorded_redirects = !known_redirects.empty();
            for (const StorageRedirect& r : pending_redirects_) {
                const bool known = std::any_of(known_redirects.begin(), known_redirects.end(),
                                               [&](const StorageRedirect& o) { return o.same_target(r); });
                if (!known && r.entry < entries.size()) {
                    entries[r.entry].resource_id = 0; entries[r.entry].offset = 0; entries[r.entry].size = 0;
                    entries[r.entry].view = GpuTextureViewDesc{};
                    diagnostics_ |= BridgeDiag::StorageViewNoUsage;
                    ++stats_.storage_views_format_mismatch;
                    if (!r.atomic_image && r.entry < m.group->entries.size()) {
                        TextureInfo tinfo{};
                        const bool has_t = device_.texture_info(r.texture, &tinfo);
                        const pso::DxgiFormat dxgi = has_t ? tinfo.format : pso::DxgiFormat::UNKNOWN;
                        const uint8_t recommended =
                            recommended_storage_hint_format(dxgi, r.format, r.depth_twin, r.stencil_twin);
                        if (r.storage_format != recommended) {
                            record_storage_format_hint(
                                StorageFormatHintKind::FormatMismatch, m.shader_hash,
                                m.group->entries[r.entry].visibility, static_cast<uint32_t>(m.plan_index),
                                m.group->entries[r.entry].binding, dxgi, r.format, r.storage_format, r.depth_twin,
                                r.stencil_twin);
                        }
                    }
                }
            }
            pending_redirects_.clear();
            const bool log_refresh = bind_group_create_log::enabled();
            const bind_group_create_log::RefreshClass refresh_class =
                log_refresh ? bind_group_create_log::classify_refresh(m.logged_entries.empty(), m.logged_entries, entries,
                                                                        m.group->entries)
                            : bind_group_create_log::RefreshClass::First;
            bool refresh_created = false;
            const size_t bytes = entries.size() * sizeof(GpuBindGroupEntry2);
            const uint32_t old_id = m.built.gpu_id;
            const uint32_t flags = (m.group->header.flags & GpuLayoutFlags::BindingArrays) != 0
                                       ? GpuBindGroupFlags::BindingArrays
                                       : 0u;
            dynamic_cbv::patch_set_bind_group_offsets(encoder_, m.set_offsets, pending_dyn_.offsets,
                                                      pending_dyn_.root_const_mask);
            if (!was_invalidated && !m.dyn.static_entries.empty() && m.dyn.static_entries_equal(entries)) {
                ++stats_.bind_groups_refresh_dyn_patched;
            } else if (device_.is_device_shared_mode() && !has_recorded_redirects && !entries.empty()) {
                // Device-shared bind groups are strictly immutable across command lists: acquire an
                // existing live/warm group with the refreshed content, or create a new immutable one
                // via defer_device_object, and repoint this entry's SetBindGroup2 packets.
                const uint64_t content = hash_combine64(
                    hash_combine64(splitmix64(m.group->id), flags), fnv1a_hash64(entries.data(), bytes));
                // #2419: entries now hold resolved GPU (buffer_id, offset, size); safe to warm-pool.
                const bool allow_warm = true;
                bool was_shared = false;
                bool was_pinned = false;
                const uint32_t new_id = device_.create_or_acquire_shared_bind_group(
                    content, m.group->id, flags, entries, allow_warm, &was_shared, prelude,
                    /*skip_budget_touch=*/true, &was_pinned);
                if (was_pinned) {
                    note_prepinned_budget_bind_group_locked(new_id);
                }
                for (const size_t at : m.set_offsets) {
                    encoder_.patch(at, &new_id, sizeof(new_id));
                }
                m.built.gpu_id = new_id;
                m.entries_offset = kNoPacket;
                refresh_owned_ids_.push_back(new_id);
                if (was_shared) {
                    ++stats_.bind_groups_shared;
                } else {
                    ++stats_.bind_groups_refresh_created;
                    ++stats_.bind_groups_refresh_split;
                    refresh_created = true;
                }
            } else {
                const auto shared = shared_groups_.find(old_id);
                const auto members = std::equal_range(member_ids.begin(), member_ids.end(), old_id);
                if ((shared != shared_groups_.end() && shared->second.refs > 1) || members.second - members.first > 1) {
                    // #663: other entries bind this group with its present content: this entry gets a
                    // group of its own, and its SetBindGroup2 packets are pointed at it.
                    GpuCreateBindGroup2Payload header{};
                    header.id = device_.allocate_id();
                    header.layout_id = m.group->id;
                    header.entry_count = static_cast<uint32_t>(entries.size());
                    header.flags = flags;
                    prelude.emit_packet(GpuOpcode::CreateBindGroup2, &header, sizeof(header), entries.data(),
                                        static_cast<uint32_t>(bytes));
                    for (const size_t at : m.set_offsets) {
                        encoder_.patch(at, &header.id, sizeof(header.id));
                    }
                    if (members.first != members.second) {
                        member_ids.erase(members.first);
                    }
                    m.built.gpu_id = header.id;
                    m.entries_offset = kNoPacket;
                    refresh_owned_ids_.push_back(header.id);
                    track_and_pin_budget_bind_group_locked(header.id);
                    ++stats_.bind_groups_refresh_created;
                    ++stats_.bind_groups_refresh_split;
                    refresh_created = true;
                } else {
                    if (shared != shared_groups_.end()) {
                        // Its only entry rewrites it below: no later miss may share the old content.
                        if (const auto c = shared_by_content_.find(shared->second.hash);
                            c != shared_by_content_.end() && c->second == old_id) {
                            shared_by_content_.erase(c);
                        }
                        shared_groups_.erase(shared);
                    }
                    if (m.entries_offset != kNoPacket) {
                        encoder_.patch(m.entries_offset, entries.data(), bytes);
                    } else {
                        // Created by an earlier recording of this list: create it again under the same id.
                        GpuCreateBindGroup2Payload header{};
                        header.id = m.built.gpu_id;
                        header.layout_id = m.group->id;
                        header.entry_count = static_cast<uint32_t>(entries.size());
                        header.flags = flags;
                        prelude.emit_packet(GpuOpcode::CreateBindGroup2, &header, sizeof(header), entries.data(),
                                            static_cast<uint32_t>(bytes));
                        ++stats_.bind_groups_refresh_created;
                        refresh_created = true;
                    }
                }
            }
            m.dyn.static_entries = entries;
            m.dyn.root_const_dyn_mask = pending_dyn_.root_const_mask;
            if (log_refresh) {
                bind_group_create_log::note_refresh(refresh_class, refresh_created);
                m.logged_entries = entries;
            }
            cl_hot_.forget_bg(m.built.gpu_id);
            ++refreshed;
            ++stats_.memory_bind_groups_refreshed;
        }
        const uint64_t bg_key = m.group->hot_meta.has_rw_storage_buffers() ? m.built.key_hash : 0ull;
        note_bind_group_used_locked(m.built, m.built.gpu_id, bg_key, /*allow_dedup=*/false);
        pin_budget_bind_group_locked(m.built.gpu_id);
        sync_bound_textures(*m.group, m.built, prelude, &execute_tex_sync_dedup);
    }
    drain_invalidations_locked();
    return refreshed;
}

void CommandListBridge::sync_bound_textures(const StateBridgeDevice::GroupLayoutRecord& group,
                                            const d3d::CachedBindGroup& cached,
                                            CommandEncoder& target,
                                            RecordingTextureSyncDedup* dedup) {
    if (!group.hot_meta.has_srv_textures() || !device_.options().sync_texture_memory) {
        return;
    }
    const auto& gen_fn = device_.options().texture_sync_generation;
    const uint64_t base_gen =
        dedup != nullptr ? (device_.retire_epoch() ^ (device_.residency_epoch() * 0x9e3779b97f4a7c15ull)) : 0ull;
    for (size_t i = 0; i < cached.entries.size() && i < group.joins.size(); ++i) {
        const d3d::BindGroupEntry& e = cached.entries[i];
        if (e.kind == d3d::BindResourceKind::TextureView && e.resource_id != 0 &&
            (e.view.kind == d3d::DescriptorKind::Srv ||
             group.joins[i].register_class == d3d::DescriptorRangeType::Srv)) {
            const uint64_t tex_gen =
                dedup != nullptr ? (base_gen ^ (gen_fn ? (gen_fn(e.resource_id) * 0x517cc1b727220a95ull) : 0ull))
                                 : 0ull;
            if (dedup != nullptr && dedup->check_and_mark(e.resource_id, tex_gen)) {
                ++stats_.texture_sync_dedup_hits;
                continue;
            }
            if (device_.options().sync_texture_memory(e.resource_id, target)) {
                ++stats_.texture_memory_syncs;
            }
        }
    }
}

// Depth and depth-stencil formats: WebGPU cannot bind them as storage textures.
static bool is_depth_stencil_format(pso::DxgiFormat f) {
    return is_depth_stencil_dxgi_format(f);
}

static uint32_t resource_type_for_layout(uint8_t layout_type) noexcept {
    switch (static_cast<GpuBindingLayoutType>(layout_type)) {
    case GpuBindingLayoutType::Buffer:
        return static_cast<uint32_t>(GpuBindResourceType::Buffer);
    case GpuBindingLayoutType::Sampler:
        return static_cast<uint32_t>(GpuBindResourceType::Sampler);
    default:
        return static_cast<uint32_t>(GpuBindResourceType::TextureView);
    }
}

// True when a descriptor-heap entry's resolved resource kind disagrees with the pipeline layout
// entry's expected binding type (for example, an Xbox bindless descriptor-heap slot currently
// holding a buffer SRV/UAV where the shader declares a texture/storage-texture/sampler, or an
// image SRV/UAV where the shader declares a buffer/sampler). Preserves the legacy unreflected
// conventional-layout CBV-in-Texture-slot case (content_id == 0, DescriptorKind::Cbv, Texture).
static bool bind_entry_kind_mismatches_layout(const d3d::BindGroupEntry& e,
                                              const GpuBindGroupLayoutEntry& layout,
                                              uint64_t group_content_id) noexcept {
    const auto lt = static_cast<GpuBindingLayoutType>(layout.type);
    switch (e.kind) {
    case d3d::BindResourceKind::Buffer:
        if (lt == GpuBindingLayoutType::Buffer) {
            return false;
        }
        if (group_content_id == 0 && e.view.kind == d3d::DescriptorKind::Cbv &&
            lt == GpuBindingLayoutType::Texture) {
            return false;
        }
        return true;
    case d3d::BindResourceKind::TextureView:
        return lt != GpuBindingLayoutType::Texture && lt != GpuBindingLayoutType::StorageTexture && !(lt == GpuBindingLayoutType::Buffer && layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage) && layout.view_dimension != 0);
    case d3d::BindResourceKind::Sampler:
        return lt != GpuBindingLayoutType::Sampler;
    case d3d::BindResourceKind::RootConstants:
        return lt != GpuBindingLayoutType::Buffer;
    case d3d::BindResourceKind::Null:
        return false;
    }
    return false;
}

void CommandListBridge::gpu_entries(const StateBridgeDevice::GroupLayoutRecord& group,
                                    const d3d::CachedBindGroup& cached,
                                    CommandEncoder& side,
                                    std::vector<GpuBindGroupEntry2>* result,
                                    uint64_t shader_hash,
                                    uint32_t group_index) {
    std::vector<GpuBindGroupEntry2>& entries = *result;
    entries.assign(cached.entries.size(), GpuBindGroupEntry2{});
    pending_redirects_.clear();
    pending_relocations_.clear();
    pending_view_ids_.clear();
    pending_unknown_texture_ = false;
    // Batch-pin every referenced buffer/texture BEFORE checking retired() (one lock pair per group
    // instead of per entry), preserving the concurrent Resource::~Resource handoff ordering.
    gpu_entry_pin_scratch_.clear();
    const size_t entry_count = std::min(entries.size(), group.entries.size());
    const uint64_t layout_manifest_id = group.from_manifest ? 1ull : group.header.content_id;
    for (size_t i = 0; i < entry_count; ++i) {
        const d3d::BindGroupEntry& e = cached.entries[i];
        if ((e.kind == d3d::BindResourceKind::Buffer || e.kind == d3d::BindResourceKind::TextureView) &&
            e.resource_id != 0 &&
            !bind_entry_kind_mismatches_layout(e, group.entries[i], layout_manifest_id)) {
            gpu_entry_pin_scratch_.push_back(e.resource_id);
        }
    }
    if (!gpu_entry_pin_scratch_.empty()) {
        note_recorded_resources(gpu_entry_pin_scratch_);
    }
    const bool any_retired = device_.any_retired_resources(gpu_entry_pin_scratch_);
    const auto relocated = [this](size_t entry, bool storage, uint64_t va, uint64_t size, uint64_t binding_size,
                                  uint32_t id, uint64_t offset) {
        pending_relocations_.push_back({static_cast<uint32_t>(entry), storage, va, size, binding_size, id, offset});
    };
    for (size_t i = 0; i < entry_count; ++i) {
        const d3d::BindGroupEntry& e = cached.entries[i];
        const GpuBindGroupLayoutEntry& layout = group.entries[i];
        GpuBindGroupEntry2& out = entries[i];
        out.binding = layout.binding;
        if (i < group.joins.size()) {
            out.array_index = static_cast<uint16_t>(group.joins[i].array_index);  // 0 outside binding arrays
        }
        if (bind_entry_kind_mismatches_layout(e, layout, layout_manifest_id)) {
            out.resource_type = resource_type_for_layout(layout.type);
            diagnostics_ |= BridgeDiag::NullBinding;
            continue;
        }
        if (bind_root_phase_entry(group, i, e, &out)) continue;  // a mesh stage's raw root SRV (ROADMAP N2)
        switch (e.kind) {
        case d3d::BindResourceKind::Buffer: {
            out.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            if (e.resource_id != 0 && any_retired && device_.retired(e.resource_id)) {
                diagnostics_ |= BridgeDiag::NullBinding;  // G66 (#691): destroyed buffer, see TextureView
                ++stats_.retired_resources_nulled;
                break;
            }
            out.resource_id = e.resource_id;
            out.offset = e.offset;
            const bool uniform_layout =
                layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform);
            // G66 (#691): a constant-buffer view with no size (a console descriptor of zero
            // records) would bind "to the end of the buffer": past WebGPU's 64 KiB uniform limit,
            // and at the view's 16-byte offset it skipped the relocation below and invalidated the
            // bind group (every draw using it). Bind the stage's block (or the 64 KiB a uniform
            // binding may cover) from the view's start, within the buffer.
            uint64_t view_size = e.size;
            if (uniform_layout && view_size == 0) {
                const uint64_t allocated = device_.buffer_allocated_size(e.resource_id);
                const uint64_t room = allocated > e.offset ? allocated - e.offset : 0;
                const uint64_t block = layout.min_binding_size != 0 ? align_up(layout.min_binding_size, 16u)
                                                                    : kMaxUniformBindingSize;
                view_size = std::min<uint64_t>({room, block, kMaxUniformBindingSize});
            }
            out.size = view_size;
            // WebGPU binds uniform buffers only at 256-byte aligned offsets; the title's constant
            // buffers are 16-byte aligned (Xbox). Relocate to a copy at an aligned offset.
            if (uniform_layout && e.offset % kUniformOffsetAlignment != 0) {
                const uint64_t base = device_.buffer_gpu_va(e.resource_id);
                uint32_t id = 0;
                uint64_t offset = 0;
                // A reflected stage (G62) gives the binding's minimum size: the home covers it,
                // zero past the view's bytes.
                const uint64_t home = std::max<uint64_t>(view_size, layout.min_binding_size);
                if (base != 0 && view_size != 0 && device_.options().relocate_uniform &&
                    device_.options().relocate_uniform(base + e.offset, view_size, home, &id, &offset)) {
                    relocated(i, false, base + e.offset, view_size, home, id, offset);
                    out.resource_id = id;
                    out.offset = offset;
                    // The relocated home is a whole multiple of 256 bytes (zero past the view).
                    out.size = align_up(home, kUniformOffsetAlignment);
                } else {
                    // No copy (GPU-only memory, no bytes): an unaligned uniform offset would
                    // invalidate the bind group and every draw using it. Bound null instead.
                    diagnostics_ |= BridgeDiag::UnalignedUniform | BridgeDiag::NullBinding;
                    out.resource_id = 0;
                    out.offset = 0;
                    out.size = 0;
                }
            } else if (layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                       layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage) &&
                       e.offset % kUniformOffsetAlignment != 0) {
                // O36: storage bindings need a 256-byte aligned offset too (WebGPU's
                // minStorageBufferOffsetAlignment); a read-only view at any other offset is bound
                // as a relocated copy whose first byte is the view's (see relocate_storage).
                const uint64_t base = device_.buffer_gpu_va(e.resource_id);
                uint32_t id = 0;
                uint64_t offset = 0;
                // G66: a root SRV/UAV has no view size (D3D12 bounds it by the end of its
                // resource). The title's UI vertex stage reads the same root SRV both as a uniform
                // header and as read-only storage (vertex pulling, LEGAL NOTICES alpha mask): the
                // uniform was relocated, this binding was left at the unaligned offset and nulled.
                // Copy the memory that follows, up to the end of the buffer and at most 64 KiB
                // (the stage clamps its reads to arrayLength).
                uint64_t copy_size = view_size;
                if (copy_size == 0) {
                    const uint64_t allocated = device_.buffer_allocated_size(e.resource_id);
                    const uint64_t room = allocated > e.offset ? allocated - e.offset : 0;
                    copy_size = std::min<uint64_t>(room, kMaxRootStorageRelocBytes);
                }
                if (base != 0 && copy_size != 0 && device_.options().relocate_storage &&
                    device_.options().relocate_storage(base + e.offset, copy_size, &id, &offset)) {
                    relocated(i, true, base + e.offset, copy_size, 0, id, offset);
                    out.resource_id = id;
                    out.offset = offset;
                    out.size = align_up(copy_size, 4u);
                    ++stats_.storage_relocated;
                } else {
                    diagnostics_ |= BridgeDiag::UnalignedStorage;
                }
            } else if (layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                       layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage) &&
                       e.offset % kUniformOffsetAlignment != 0) {
                // Wave 3 / R8 #2 (#2419): writable Storage UAV at a non-256B-aligned offset.
                // Relocate to a bounded 256B-aligned Storage|CopySrc|CopyDst home buffer; the
                // bridge copies orig -> home before the compute dispatch or graphics render pass
                // and home -> orig after it so subsequent readers see exact GPU writes.
                const uint64_t allocated = device_.buffer_allocated_size(e.resource_id);
                uint64_t copy_size = view_size;
                if (copy_size == 0) {
                    const uint64_t room = allocated > e.offset ? allocated - e.offset : 0;
                    copy_size = std::min<uint64_t>(room, storage_home_reloc::kMaxRootWritableRelocBytes);
                } else if (allocated != 0) {
                    const uint64_t room = allocated > e.offset ? allocated - e.offset : 0;
                    copy_size = std::min<uint64_t>(copy_size, room);
                }
                const uint64_t copy_bytes = copy_size & ~uint64_t{3};
                storage_home_reloc::HomeBinding home{};
                bool home_created = false;
                std::vector<uint32_t> evicted_homes;
                if ((e.offset & 3u) == 0 && copy_bytes >= 4u &&
                    device_.storage_home_reloc().acquire(
                        e.resource_id, e.offset, copy_bytes, [this] { return device_.allocate_id(); }, &home,
                        &home_created, &evicted_homes)) {
                    if (home_created) {
                        GpuCreateBufferPayload cb{};
                        cb.id = home.home_id;
                        cb.byte_size = home.bucket_bytes;
                        cb.usage_flags =
                            GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst;
                        device_.emit_device_object(cb.id, side, [&](CommandEncoder& dst) {
                            dst.emit_pod(GpuOpcode::CreateBuffer, cb);
                        });
                    }
                    for (const uint32_t ev_id : evicted_homes) {
                        device_.defer_destroy_resource(ev_id);
                    }
                    note_recorded_resource(home.home_id);
                    relocated(i, true, 0ull, copy_bytes, align_up(copy_size, 4u), home.home_id, home.home_offset);
                    out.resource_id = home.home_id;
                    out.offset = home.home_offset;
                    out.size = align_up(copy_size, 4u);
                    ++stats_.storage_relocated;
                } else {
                    diagnostics_ |= BridgeDiag::UnalignedStorage;
                }
            } else if (layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) && view_size != 0 &&
                       (layout.min_binding_size != 0
                            ? layout.min_binding_size > view_size
                            : layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform) &&
                                  view_size % kUniformOffsetAlignment != 0)) {
                // Xbox constant-buffer views are 16-byte multiples, and a stage may declare a larger
                // uniform block than the view (on the console it reads whatever memory follows).
                // WebGPU needs the binding to cover the block: bind up to the stage's reflected
                // minimum (G62). Without one the block size is unknown here: bind the view through
                // to the rest of its buffer, at most the 64 KiB uniform binding limit (the memory
                // that follows, as on the console), at least the 256-byte minimum of PC D3D12.
                // Extend the range when the buffer has the room; otherwise bind a relocated copy
                // whose bytes past the view are zero (the zero-extension WebGPU needs, not data).
                const uint64_t target = layout.min_binding_size != 0 ? layout.min_binding_size
                                                                     : align_up(view_size, kUniformOffsetAlignment);
                // Room: the WebGPU buffer behind the view, including the zero padding a buffer
                // smaller than a uniform block is allocated with (Resource::initialize).
                const uint64_t base = device_.buffer_gpu_va(e.resource_id);
                const uint64_t allocated = device_.buffer_allocated_size(e.resource_id);
                const uint64_t room = allocated > e.offset ? allocated - e.offset : 0;
                if (base != 0 && room != 0) {
                    out.size = std::min<uint64_t>(target, room);
                    if (layout.min_binding_size == 0 && room >= target) {
                        out.size = std::min<uint64_t>(room, kMaxUniformBindingSize);
                    }
                }
                const bool uniform = layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform);
                uint32_t id = 0;
                uint64_t offset = 0;
                if (uniform && room < target && base != 0 && device_.options().relocate_uniform &&
                    device_.options().relocate_uniform(base + e.offset, view_size, target, &id, &offset)) {
                    relocated(i, false, base + e.offset, view_size, target, id, offset);
                    out.resource_id = id;
                    out.offset = offset;
                    out.size = align_up(target, kUniformOffsetAlignment);
                    ++stats_.uniforms_zero_extended;
                }
            } else if (layout.type != static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                       (e.view.kind == d3d::DescriptorKind::Cbv || e.view.kind == d3d::DescriptorKind::Srv) &&
                       e.size != 0 && e.size % kUniformOffsetAlignment != 0) {
                // A constant-buffer or read-only buffer view in a slot the conventional (root-
                // signature) layout does not describe as a buffer: the stage's translated code may
                // still read it as a uniform block whose size this layer does not know. Bind it
                // through to the rest of its buffer (at most 64 KiB, the memory that follows, as on
                // the console; the zero padding of a small buffer), at least 256 bytes; when the
                // buffer has less room, as a relocated copy zero past the view's bytes (what D3D12's
                // bounds-checked reads past a buffer view return).
                const uint64_t target = align_up(e.size, kUniformOffsetAlignment);
                const uint64_t base = device_.buffer_gpu_va(e.resource_id);
                const uint64_t allocated = device_.buffer_allocated_size(e.resource_id);
                const uint64_t room = allocated > e.offset ? allocated - e.offset : 0;
                uint32_t id = 0;
                uint64_t offset = 0;
                if (room >= target && e.offset % kUniformOffsetAlignment == 0) {
                    out.size = std::min<uint64_t>(room, kMaxUniformBindingSize);
                } else if (base != 0 && device_.options().relocate_uniform &&
                           device_.options().relocate_uniform(base + e.offset, e.size, target, &id, &offset)) {
                    relocated(i, false, base + e.offset, e.size, target, id, offset);
                    out.resource_id = id;
                    out.offset = offset;
                    out.size = target;
                    ++stats_.uniforms_zero_extended;
                }
            }
            // G66 (#691): WebGPU binds uniform and storage buffers only at 256-byte aligned
            // offsets; any other offset invalidates the bind group and every draw using it (a
            // zero-record console view at a 16-byte offset turned a whole capture black). What is
            // still unaligned here (no relocated copy) is bound null: a zero resource, as the
            // console reads a view without records.
            if (layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) && out.resource_id != 0 &&
                out.offset % kUniformOffsetAlignment != 0) {
                diagnostics_ |= (uniform_layout ? BridgeDiag::UnalignedUniform : BridgeDiag::UnalignedStorage) |
                                BridgeDiag::NullBinding;
                out.resource_id = 0;
                out.offset = 0;
                out.size = 0;
            }
            break;
        }
        case d3d::BindResourceKind::TextureView: {
            const bool atomic_img_slot = layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) && layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage) && layout.view_dimension != 0;
            out.resource_type = static_cast<uint32_t>(atomic_img_slot ? GpuBindResourceType::Buffer : GpuBindResourceType::TextureView);
            if (e.resource_id != 0 && any_retired && device_.retired(e.resource_id)) {
                diagnostics_ |= BridgeDiag::UnknownTexture | BridgeDiag::NullBinding;
                ++stats_.retired_resources_nulled;
                break;
            }
            out.resource_id = e.resource_id;
            out.view = texture_view_desc(e.view);
            TextureInfo info{};
            const bool known = e.resource_id != 0 && device_.texture_info(e.resource_id, &info);
            if (e.resource_id != 0 && !known) { pending_unknown_texture_ = true; }
            if (atomic_img_slot) {
                const uint8_t own = known ? static_cast<uint8_t>(host_texture_format(info, device_.options().features)) : 0u;
                try_atomic_image_redirect(i, layout, e.resource_id, known, info, own, out.view, side, &out);
                break;
            }
            if (layout.type == static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture)) {
                // A storage view needs a texture created with STORAGE_BINDING; binding one of a
                // texture without it would invalidate the whole command buffer. Bound null instead.
                // The texture's own format (or its sRGB sibling) must be the stage's storage format.
                const uint8_t own =
                    known ? static_cast<uint8_t>(host_texture_format(info, device_.options().features)) : 0u;
                const bool format_ok =
                    layout.storage_format == 0 || own == layout.storage_format ||
                    own == static_cast<uint8_t>(
                               pso::srgb_sibling(static_cast<pso::WgpuTextureFormat>(layout.storage_format)));
                const bool depth_texture = e.resource_id != 0 && known &&
                                           (is_depth_stencil_format(info.format) ||
                                            device_.is_depth_resource(e.resource_id));
                StorageRedirect twin;
                if (depth_texture && depth_twin_redirect(layout, e.resource_id, info, out.view, side, &twin)) {
                    // Backlog 35: WebGPU has no storage access on depth formats. The stage's
                    // writes go to a colour twin, copied into the depth plane after the dispatch.
                    twin.entry = i;
                    out.resource_id = twin.intermediate;
                    note_recorded_resource(twin.intermediate);
                    out.view = GpuTextureViewDesc{};
                    out.view.format = twin.storage_format;
                    out.view.dimension = twin.dimension;
                    out.view.base_mip_level = static_cast<uint16_t>(twin.mip);
                    out.view.mip_level_count = 1;
                    out.view.base_array_layer = twin.base_layer;
                    out.view.array_layer_count = twin.layer_count;
                    pending_redirects_.push_back(twin);
                    ++(twin.stencil_twin ? stats_.stencil_twin_bindings : stats_.depth_twin_bindings);
                } else if (depth_texture) {
                    ++stats_.storage_views_depth_untwinned;  // no twin possible: the writes are lost
                    const bool stencil_aspect = out.view.aspect == static_cast<uint8_t>(GpuTextureAspect::StencilOnly);
                    const uint8_t depth_wgpu = texture_format_code(info.format, pso::FormatUsage::DepthStencil,
                                                                   device_.options().features, nullptr);
                    const uint64_t sh = shader_hash != 0 ? shader_hash
                                                         : shader_hash_for_visibility(d3d::BindPoint::Compute, layout.visibility);
                    record_storage_format_hint(StorageFormatHintKind::DepthUntwinned, sh, layout.visibility,
                                               group_index, layout.binding, info.format,
                                               depth_wgpu != 0 ? depth_wgpu : own, layout.storage_format, true,
                                               stencil_aspect);
                    out.resource_id = 0;
                    out.view = GpuTextureViewDesc{};
                    diagnostics_ |= BridgeDiag::StorageViewNoUsage;
                    ++stats_.storage_views_without_usage;
                } else if (StorageRedirect r;
                           e.resource_id != 0 && known && !info.storage &&
                           (info.render_target || layout.binding_type == static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly)) &&
                           storage_redirect(layout, e.resource_id, info, own, out.view, side, true, &r)) {
                    // Renderable color/HDR/integer texture whose host format lacks STORAGE_BINDING
                    // (e.g. R8Uint/R16Uint/Rg16Uint/Rg11b10Ufloat/Rgb10a2Unorm/R16Float/Rg16Float/
                    // Bgra8Unorm without tier1 or bgra8unorm-storage): write into a core lossless
                    // storage intermediate and copy back via a fullscreen render pass.
                    r.entry = i;
                    out.resource_id = r.intermediate;
                    note_recorded_resource(r.intermediate);
                    out.view.format = r.storage_format;
                    out.view.dimension = r.dimension;
                    out.view.base_mip_level = static_cast<uint16_t>(r.mip);
                    out.view.mip_level_count = 1;
                    out.view.base_array_layer = r.base_layer;
                    out.view.array_layer_count = r.layer_count;
                    pending_redirects_.push_back(r);
                    maybe_record_lossy_float_storage_hint(shader_hash != 0 ? shader_hash : shader_hash_for_visibility(d3d::BindPoint::Compute, layout.visibility), layout.visibility, group_index, layout.binding, info.format, r.format, r.storage_format);
                } else if (e.resource_id != 0 && (!known || !info.storage)) {
                    const uint8_t rec_fmt = known ? recommended_storage_hint_format(info.format, own, false, false) : 0u;
                    if (known && !format_ok && layout.storage_format != 0 && rec_fmt != 0 && layout.storage_format != rec_fmt) {
                        const uint64_t sh = shader_hash != 0 ? shader_hash
                                                             : shader_hash_for_visibility(d3d::BindPoint::Compute, layout.visibility);
                        record_storage_format_hint(StorageFormatHintKind::FormatMismatch, sh, layout.visibility,
                                                   group_index, layout.binding, info.format, own,
                                                   layout.storage_format, false, false);
                    }
                    out.resource_id = 0;
                    out.view = GpuTextureViewDesc{};
                    diagnostics_ |= BridgeDiag::StorageViewNoUsage;
                    ++stats_.storage_views_without_usage;
                } else if (StorageRedirect r;
                           e.resource_id != 0 && !format_ok &&
                           storage_redirect(layout, e.resource_id, info, own, out.view, side, false, &r)) {
                    // #482: a storage binding whose format differs from the stage's declared
                    // storage format is bound to an intermediate texture in the declared format,
                    // converted into the real texture after the dispatch (and from it before, for
                    // read/read-write access).
                    r.entry = i;
                    out.resource_id = r.intermediate;
                    note_recorded_resource(r.intermediate);
                    out.view.format = r.storage_format;
                    out.view.dimension = r.dimension;
                    out.view.base_mip_level = static_cast<uint16_t>(r.mip);
                    out.view.mip_level_count = 1;
                    out.view.base_array_layer = r.base_layer;
                    out.view.array_layer_count = r.layer_count;
                    pending_redirects_.push_back(r);
                    maybe_record_lossy_float_storage_hint(shader_hash != 0 ? shader_hash : shader_hash_for_visibility(d3d::BindPoint::Compute, layout.visibility), layout.visibility, group_index, layout.binding, info.format, r.format, r.storage_format);
                } else if (e.resource_id != 0 && !format_ok) {
                    // WebGPU requires the storage format to be the texture's: another format
                    // invalidates the bind group and the whole command buffer. Bound null instead.
                    const uint64_t sh = shader_hash != 0 ? shader_hash
                                                         : shader_hash_for_visibility(d3d::BindPoint::Compute, layout.visibility);
                    record_storage_format_hint(StorageFormatHintKind::FormatMismatch, sh, layout.visibility,
                                               group_index, layout.binding,
                                               known ? info.format : pso::DxgiFormat::UNKNOWN, own,
                                               layout.storage_format, false, false);
                    out.resource_id = 0;
                    out.view = GpuTextureViewDesc{};
                    diagnostics_ |= BridgeDiag::StorageViewNoUsage;
                    ++stats_.storage_views_format_mismatch;
                } else if (e.resource_id != 0 && layout.storage_format != 0 &&
                           out.view.format != layout.storage_format) {
                    // Storage views must match the stage's storage format (never sRGB or a
                    // reinterpreted typeless view format that createView would reject).
                    out.view.format = layout.storage_format;
                } else if (e.resource_id != 0 && layout.storage_format == 0 && own != 0 &&
                           out.view.format != 0 && out.view.format != own) {
                    // Conventional layout without an explicit storage format: keep the texture's
                    // own format so WebGPU createView does not fail on sRGB or typeless aliases.
                    out.view.format = own;
                }
            } else if (e.resource_id != 0 && !known) {
                // G70 (#691): texture was unregistered / destroyed; bind null instead of emitting
                // a bind group referencing a destroyed GPUTexture that fails queue.submit().
                out.resource_id = 0;
                out.view = GpuTextureViewDesc{};
                diagnostics_ |= BridgeDiag::UnknownTexture | BridgeDiag::NullBinding;
            }
            if (out.resource_id != 0) {
                if (layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Texture) && e.view.kind == d3d::DescriptorKind::Srv) {
                    const bool a8_as_r8 = known && info.format == pso::DxgiFormat::A8_UNORM &&
                                          (e.view.format == static_cast<uint32_t>(pso::DxgiFormat::R8_UNORM) ||
                                           e.view.format == static_cast<uint32_t>(pso::DxgiFormat::R8_TYPELESS));
                    const uint32_t cm = a8_as_r8 ? d3d::remap_a8_as_r8_component_mapping(e.view.component_mapping)
                                                 : e.view.component_mapping;
                    out.swizzle = d3d::gpu_view_swizzle(cm);  // #2419/#3379 channel order
                }
                ViewRecord vr{};
                vr.texture_id = out.resource_id;
                vr.resource_id = e.resource_id;
                vr.view = out.view;
                vr.range = d3d::view_subresource_range(e.view);
                vr.usage = d3d::view_usage(e.view);
                pending_view_ids_.push_back(device_.intern_view(vr));
            }
            break;
        }
        case d3d::BindResourceKind::Sampler: {
            out.resource_type = static_cast<uint32_t>(GpuBindResourceType::Sampler);
            bool dropped = false;
            const d3d::SamplerDesc s =
                layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Sampler)
                    ? sampler_for_binding(e.sampler, layout.binding_type, &dropped)
                    : e.sampler;
            if (dropped) {
                diagnostics_ |= BridgeDiag::SamplerApproximated;
            }
            out.resource_id = device_.intern_sampler(s, side, &diagnostics_);
            break;
        }
        case d3d::BindResourceKind::RootConstants:
            out.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            out.resource_id = device_.ensure_root_constant_ring(side);
            // Bind the whole ring slot (256 bytes, zero past the values), like a constant-buffer
            // view padded to the PC D3D12 minimum: stages may declare the constants as a larger
            // uniform block, and WebGPU rejects a binding smaller than the shader's block.
            out.size = align_up(std::max<uint32_t>(static_cast<uint32_t>(e.size), 1u), kRootConstantAlignment);
            break;
        case d3d::BindResourceKind::Null:
            out.resource_type = resource_type_for_layout(layout.type);
            if (group.joins[i].sbuf_stride_table) { bind_sbuf_stride_entry(group, cached, group.entries[i].binding, side, &out); break; }
            if (!group.joins[i].cube_array_lut && !try_relocate_raw_root_descriptor(
                    e, layout, device_.options(), &out,
                    [&](bool storage, uint64_t va, uint64_t sz, uint64_t bind_sz, uint32_t id, uint64_t off) {
                        relocated(i, storage, va, sz, bind_sz, id, off);
                        note_recorded_resource(id);
                        if (storage) ++stats_.storage_relocated;
                    })) {
                diagnostics_ |= BridgeDiag::NullBinding;
            }
            break;
        }
    }
    // Writable storage bindings left null: the dispatch using this group is dropped (backlog 39).
    // Only for translator-manifest layouts (content_id != 0), which list the bindings the shader
    // uses: a conventional root-signature layout declares every slot, so a null there says nothing.
    pending_null_writes_ = 0;
    for (size_t i = 0; layout_manifest_id != 0 && i < entries.size() && i < group.entries.size(); ++i) {
        if (entries[i].resource_id != 0) {
            continue;
        }
        const GpuBindGroupLayoutEntry& layout = group.entries[i];
        const bool tex = layout.type == static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture) &&
                         layout.binding_type != static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly);
        const bool buf = layout.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                         layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage);
        if (tex || buf) {
            ++pending_null_writes_;
        }
    }
    dynamic_cbv::lift_dynamic_buffer_offsets(
        group.entries, cached.entries, entries, pending_relocations_,
        [this](uint32_t id) { return device_.buffer_allocated_size(id); }, &pending_dyn_);
}

bool CommandListBridge::storage_redirect(const GpuBindGroupLayoutEntry& layout, uint32_t resource_id,
                                         const TextureInfo& info, uint8_t own_format, const GpuTextureViewDesc& view,
                                         CommandEncoder& side, bool allow_render_copy_out, StorageRedirect* out) {
    using D = GpuTextureViewDimension;
    const uint32_t features = device_.options().features;
    // Compute or fragment only: the conversions run as dispatches next to the stage's own (compute),
    // or around the render pass (fragment).
    // Vertex and mixed vertex/fragment bindings are converted the same way as fragment ones.
    const bool compute_only = (layout.visibility & ~GpuShaderStageBits::Compute) == 0;
    const bool render_only = (layout.visibility & GpuShaderStageBits::Compute) == 0;
    if (layout.visibility == 0 || (!compute_only && !render_only) || info.sample_count > 1) {
        return false;
    }
    const D dim = layout.view_dimension == static_cast<uint8_t>(D::Undefined) ? D::Dim2D
                                                                             : static_cast<D>(layout.view_dimension);
    const bool volume = info.dimension == GpuTextureDimension::Dim3D;
    uint8_t target_format = own_format;
    uint8_t inter_format = layout.storage_format;
    const bool read_only = layout.binding_type == static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly);
    if (allow_render_copy_out) {
        if (!read_only && ((!compute_only && !is_int_format(target_format)) || volume ||
                           info.dimension != GpuTextureDimension::Dim2D || (dim != D::Dim2D && dim != D::Dim2DArray))) {
            return false;
        }
        // D3D12 UAV writes raw linear bits even on *_SRGB resources: render back through the
        // linear sibling view format when available so gamma encoding is not applied twice.
        if (is_srgb_format(static_cast<pso::WgpuTextureFormat>(target_format))) {
            const pso::WgpuTextureFormat lin = pso::srgb_sibling(static_cast<pso::WgpuTextureFormat>(target_format));
            if (lin != pso::WgpuTextureFormat::Undefined) target_format = static_cast<uint8_t>(lin);
        }
        if (inter_format == 0) inter_format = preferred_storage_intermediate_format(target_format);
        const bool fmt_compat = read_only
            ? (is_int_format(target_format) ? int_storage_redirect_compatible(target_format, inter_format, features)
                                            : (!is_int_format(inter_format) && convertible_float_storage_format(inter_format, features)))
            : storage_redirect_formats_compatible(target_format, inter_format, features, /*allow_render_copy_out=*/true);
        if (!fmt_compat) return false;
    } else {
        if (!storage_redirect_formats_compatible(own_format, layout.storage_format, features, false)) return false;
    }
    if ((dim == D::Dim3D) != volume || (dim != D::Dim3D && dim != D::Dim2D && dim != D::Dim2DArray) ||
        view.base_mip_level >= std::max(info.mip_levels, 1u)) {
        return false;
    }
    StorageRedirect r;
    r.texture = resource_id;
    r.format = target_format;
    r.storage_format = inter_format;
    r.dimension = static_cast<uint8_t>(dim);
    r.access = layout.binding_type;
    r.mip = view.base_mip_level;
    const uint32_t layers = volume ? 1u : std::max(info.depth_or_array_size, 1u);
    r.base_layer = volume ? 0u : view.base_array_layer;
    if (r.base_layer >= layers) {
        return false;
    }
    const uint32_t avail = layers - r.base_layer;
    r.layer_count =
        dim == D::Dim2DArray ? (view.array_layer_count != 0 ? std::min(view.array_layer_count, avail) : avail) : 1u;
    if (r.layer_count == 0) {
        return false;
    }
    r.extent[0] = mip_extent(info.width, r.mip);
    r.extent[1] = mip_extent(info.height, r.mip);
    r.extent[2] = volume ? mip_extent(info.depth_or_array_size, r.mip) : r.layer_count;
    r.render_copy_out = allow_render_copy_out && !read_only;
    r.intermediate = device_.intermediate_storage_texture(resource_id, info, inter_format, side, false, r.mip);
    *out = r;
    return true;
}

bool CommandListBridge::depth_twin_redirect(const GpuBindGroupLayoutEntry& layout, uint32_t resource_id,
                                            const TextureInfo& info, const GpuTextureViewDesc& view,
                                            CommandEncoder& side, StorageRedirect* out) {
    const DepthTwinRedirectPlan plan = plan_depth_twin_redirect(
        layout, info.format, info.created_format, info.width, info.height, info.depth_or_array_size,
        info.mip_levels, info.sample_count, info.dimension, view, device_.options().features);
    if (!plan.supported) {
        return false;
    }
    StorageRedirect r;
    r.texture = resource_id;
    r.format = plan.depth_format;
    r.storage_format = plan.storage_format;
    r.dimension = plan.dimension;
    r.access = layout.binding_type;
    r.mip = plan.mip;
    r.base_layer = plan.base_layer;
    r.layer_count = plan.layer_count;
    r.extent[0] = plan.extent[0];
    r.extent[1] = plan.extent[1];
    r.extent[2] = plan.extent[2];
    r.depth_twin = true;
    r.stencil_twin = plan.stencil;
    r.depth_format = plan.depth_format;
    r.depth_encoding = plan.encoding;
    r.intermediate =
        device_.intermediate_storage_texture(resource_id, info, plan.storage_format, side, plan.stencil, r.mip);
    *out = r;
    return true;
}

bool CommandListBridge::emit_stencil_twin_in(const StorageRedirect& r) {
    bool copied = false;
    for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
        if (!stencil_twin_.needs_copy_in(r.texture, r.mip, layer, r.intermediate)) {
            continue;
        }
        const StateBridgeDevice::StencilTwinPipelines p =
            device_.stencil_twin_pipelines(r.depth_format, r.storage_format, encoder_);
        const uint32_t group = device_.depth_twin_group(p.in_layout, r.texture, r.intermediate, true,
                                                        r.storage_format, r.mip, layer, encoder_, true);
        encoder_.set_compute_pipeline(p.in_pipeline);
        const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
        encoder_.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
        note_recorded_resource(r.texture);
        note_recorded_resource(r.intermediate);
        note_recorded_resource(group);
        encoder_.dispatch_compute((r.extent[0] + 7u) / 8u, (r.extent[1] + 7u) / 8u, 1u);
        stencil_twin_.note_copied_in(r.texture, r.mip, layer, r.intermediate);
        ++stats_.stencil_twin_copies_in;
        copied = true;
    }
    return copied;
}

void CommandListBridge::emit_stencil_twin_out(const StorageRedirect& r) {
    for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
        emit_stencil_twin_out_sub(r, r.mip, layer);
    }
}

void CommandListBridge::emit_stencil_twin_out_sub(const StorageRedirect& r, uint32_t mip, uint32_t layer) {
    if (!stencil_twin_.needs_copy_out(r.texture, mip, layer)) {
        return;
    }
    const StateBridgeDevice::StencilTwinPipelines p =
        device_.stencil_twin_pipelines(r.depth_format, r.storage_format, encoder_);
    const uint32_t group = device_.depth_twin_group(p.out_layout, r.texture, r.intermediate, false, r.storage_format,
                                                    mip, layer, encoder_, true);
    // The twin holds the whole subresource (it was copied in before the stage ran), so the pass
    // clears the stencil plane to 0 and the eight masked draws set every bit the twin holds.
    GpuBeginRenderPassPayload pass{};
    pass.color_count = 0;
    GpuRenderPassDepthStencilAttachment& a = pass.depth_stencil;
    a.texture_id = r.texture;
    a.depth_read_only = pso::has_depth_aspect(static_cast<pso::WgpuTextureFormat>(r.depth_format)) ? 1 : 0;
    a.stencil_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    a.stencil_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    a.stencil_clear_value = 0;
    a.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    a.view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
    a.view.base_mip_level = static_cast<uint16_t>(mip);
    a.view.mip_level_count = 1;
    a.view.base_array_layer = layer;
    a.view.array_layer_count = 1;
    encoder_.emit_packet(GpuOpcode::BeginRenderPass, &pass, sizeof(pass));
    ++stats_.render_passes;
    const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
    for (uint32_t bit = 0; bit < 8; ++bit) {
        encoder_.set_pipeline(p.out_pipeline[bit]);
        if (bit == 0) {
            encoder_.emit_pod(GpuOpcode::SetBindGroup2, set);
        }
        const GpuSetStencilReferencePayload ref{1u << bit};
        encoder_.emit_pod(GpuOpcode::SetStencilReference, ref);
        encoder_.draw(3, 1, 0, 0);
        ++stats_.stencil_twin_draws;
    }
    note_recorded_resource(r.texture);
    note_recorded_resource(r.intermediate);
    note_recorded_resource(group);
    encoder_.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);
    stencil_twin_.note_copied_out(r.texture, mip, layer);
    ++stats_.stencil_twin_copies_out;
    invalidate_pass_bindings();
    compute_pass_valid_ = false;
    compute_pipeline_bound_ = 0;
    compute_groups_.clear();
}

void CommandListBridge::flush_stencil_twin(uint32_t texture) {
    const auto it = stencil_twin_flush_.find(texture);
    if (it == stencil_twin_flush_.end()) {
        return;
    }
    for (const DepthTwinTracker::Sub& sub : stencil_twin_.pending_out(texture)) {
        emit_stencil_twin_out_sub(it->second, sub.mip, sub.layer);
    }
}

bool CommandListBridge::emit_depth_twin_in(const StorageRedirect& r) {
    bool copied = false;
    for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
        if (!depth_twin_.needs_copy_in(r.texture, r.mip, layer, r.intermediate)) {
            continue;
        }
        const StateBridgeDevice::DepthTwinPipelines p =
            device_.depth_twin_pipelines(r.depth_format, r.storage_format, encoder_, r.depth_encoding);
        const uint32_t group = device_.depth_twin_group(p.in_layout, r.texture, r.intermediate, true,
                                                        r.storage_format, r.mip, layer, encoder_);
        encoder_.set_compute_pipeline(p.in_pipeline);
        const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
        encoder_.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
        note_recorded_resource(r.texture);
        note_recorded_resource(r.intermediate);
        note_recorded_resource(group);
        encoder_.dispatch_compute((r.extent[0] + 7u) / 8u, (r.extent[1] + 7u) / 8u, 1u);
        depth_twin_.note_copied_in(r.texture, r.mip, layer, r.intermediate);
        ++stats_.depth_twin_copies_in;
        copied = true;
    }
    return copied;
}

void CommandListBridge::emit_depth_twin_out(const StorageRedirect& r) {
    for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
        emit_depth_twin_out_sub(r, r.mip, layer);
    }
}

void CommandListBridge::emit_depth_twin_out_sub(const StorageRedirect& r, uint32_t mip, uint32_t layer) {
    if (!depth_twin_.needs_copy_out(r.texture, mip, layer)) {
        return;
    }
    const StateBridgeDevice::DepthTwinPipelines p =
        device_.depth_twin_pipelines(r.depth_format, r.storage_format, encoder_, r.depth_encoding);
    const uint32_t group = device_.depth_twin_group(p.out_layout, r.texture, r.intermediate, false, r.storage_format,
                                                    mip, layer, encoder_);
    GpuBeginRenderPassPayload pass{};
    pass.color_count = 0;
    GpuRenderPassDepthStencilAttachment& a = pass.depth_stencil;
    a.texture_id = r.texture;
    a.depth_load_op = static_cast<uint8_t>(GpuLoadOp::Load);
    a.depth_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    if (pso::has_stencil_aspect(static_cast<pso::WgpuTextureFormat>(r.depth_format))) {
        a.stencil_read_only = 1;  // the stencil plane is untouched
    }
    a.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    a.view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
    a.view.base_mip_level = static_cast<uint16_t>(mip);
    a.view.mip_level_count = 1;
    a.view.base_array_layer = layer;
    a.view.array_layer_count = 1;
    encoder_.emit_packet(GpuOpcode::BeginRenderPass, &pass, sizeof(pass));
    ++stats_.render_passes;
    encoder_.set_pipeline(p.out_pipeline);
    const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
    encoder_.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
    note_recorded_resource(r.texture);
    note_recorded_resource(r.intermediate);
    note_recorded_resource(group);
    encoder_.draw(3, 1, 0, 0);
    encoder_.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);
    depth_twin_.note_copied_out(r.texture, mip, layer);
    ++stats_.depth_twin_copies_out;
    invalidate_pass_bindings();
    compute_pass_valid_ = false;
    compute_pipeline_bound_ = 0;
    compute_groups_.clear();
}

void CommandListBridge::flush_depth_twin(uint32_t texture) {
    // A copy out of a depth texture (read-back) sees the twin's pending writes first.
    const auto it = depth_twin_flush_.find(texture);
    if (it == depth_twin_flush_.end()) {
        return;
    }
    for (const DepthTwinTracker::Sub& sub : depth_twin_.pending_out(texture)) {
        emit_depth_twin_out_sub(it->second, sub.mip, sub.layer);
    }
}

void CommandListBridge::note_redirects_used(const std::vector<StorageRedirect>& active) {
    if (active.empty()) return;
    std::array<uint32_t, 16> ids{};
    size_t n = 0;
    for (const StorageRedirect& r : active) {
        if (n == ids.size()) {
            device_.note_intermediates_used(std::span<const uint32_t>(ids.data(), n));
            n = 0;
        }
        ids[n++] = r.intermediate;
    }
    device_.note_intermediates_used(std::span<const uint32_t>(ids.data(), n));
}

void CommandListBridge::emit_storage_conversion(const StorageRedirect& r, bool into_intermediate) {
    if (r.atomic_image) { emit_atomic_image_conversion(r, into_intermediate); return; }
    if (!into_intermediate && r.render_copy_out) {
        emit_storage_render_out(r);
        return;
    }
    const uint8_t dst_format = into_intermediate ? r.storage_format : r.format;
    const StateBridgeDevice::StorageConversionPipeline pipeline =
        device_.storage_conversion_pipeline(dst_format, r.dimension, encoder_);
    const uint32_t group = into_intermediate
                               ? device_.storage_conversion_group(pipeline, r.dimension, r.texture, r.format,
                                                                  r.intermediate, r.storage_format, r.mip,
                                                                  r.base_layer, r.layer_count, encoder_)
                               : device_.storage_conversion_group(pipeline, r.dimension, r.intermediate,
                                                                  r.storage_format, r.texture, r.format, r.mip,
                                                                  r.base_layer, r.layer_count, encoder_);
    encoder_.set_compute_pipeline(pipeline.pipeline);
    const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
    encoder_.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
    note_recorded_resource(r.texture);
    note_recorded_resource(r.intermediate);
    note_recorded_resource(group);
    const bool volume = r.dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
    const uint32_t xy = volume ? 4u : 8u;
    encoder_.dispatch_compute((r.extent[0] + xy - 1) / xy, (r.extent[1] + xy - 1) / xy,
                              volume ? (r.extent[2] + 3u) / 4u : r.extent[2]);
    ++stats_.storage_conversions;
}

void CommandListBridge::emit_storage_render_out(const StorageRedirect& r) {
    const StateBridgeDevice::StorageConversionPipeline p =
        device_.storage_render_out_pipeline(r.format, encoder_);
    for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
        const uint32_t group = device_.storage_render_out_group(p.group_layout, r.intermediate, r.storage_format,
                                                                r.texture, r.mip, layer, encoder_);
        GpuBeginRenderPassPayload pass{};
        pass.color_count = 1;
        GpuRenderPassColorAttachment& a = pass.color[0];
        a.texture_id = r.texture;
        a.load_op = static_cast<uint8_t>(GpuLoadOp::Load);
        a.store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        a.view.format = r.format;
        a.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        a.view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
        a.view.base_mip_level = static_cast<uint16_t>(r.mip);
        a.view.mip_level_count = 1;
        a.view.base_array_layer = layer;
        a.view.array_layer_count = 1;
        encoder_.emit_packet(GpuOpcode::BeginRenderPass, &pass, sizeof(pass));
        ++stats_.render_passes;
        encoder_.set_pipeline(p.pipeline);
        const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
        encoder_.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
        note_recorded_resource(r.texture);
        note_recorded_resource(r.intermediate);
        note_recorded_resource(group);
        encoder_.draw(3, 1, 0, 0);
        encoder_.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);
        ++stats_.storage_conversions;
        invalidate_pass_bindings();
        compute_pass_valid_ = false;
        compute_pipeline_bound_ = 0;
        compute_groups_.clear();
    }
}

void CommandListBridge::add_usage(const d3d::BindGroupEntry& entry, const d3d::ShaderBinding& join) {
    if (entry.resource_id == 0) {
        return;
    }
    if (entry.kind == d3d::BindResourceKind::TextureView) {
        usage_scope_.add(entry.resource_id, d3d::view_subresource_range(entry.view), d3d::view_usage(entry.view));
        pass_resources_.add_bound_texture_or_uav(entry.resource_id);
    } else if (entry.kind == d3d::BindResourceKind::Buffer) {
        d3d::ResourceUsage usage = d3d::ResourceUsage::Sampled;
        if (join.register_class == d3d::DescriptorRangeType::Uav) {
            usage = d3d::ResourceUsage::StorageWrite;
            pass_resources_.add_bound_texture_or_uav(entry.resource_id);
        } else {
            if (join.register_class == d3d::DescriptorRangeType::Srv) {
                usage = d3d::ResourceUsage::StorageRead;
            }
            pass_resources_.add_bound_ro_buffer(entry.resource_id);
        }
        usage_scope_.add(entry.resource_id, d3d::SubresourceRange{}, usage);
    }
}

bool CommandListBridge::apply_bind_groups(d3d::BindPoint bind_point,
                                          StateBridgeDevice::PipelineLayoutRecord* layout,
                                          const StateBridgeDevice::SharedBindGroupPlans& shared_plans,
                                          std::vector<BoundGroup>* bound,
                                          bool track_usage) {
    const bind_group_trace::ReasonScope trace_reason(bind_group_trace::Reason::BindRebuild);
    const std::vector<d3d::BindGroupPlan>& plans = *shared_plans;
    std::unique_lock cache_lock(cache_mutex_);
    drain_invalidations_locked(/*include_budget_evictions=*/false);
    bound->resize(layout->groups.size());
    bool null_unresolved = false, null_empty = false;  // fallback path accounting, see BridgeStats
    uint32_t null_unresolved_reason_mask = 0;
    // Cross-draw recording-time dedup requires a texture content generation hook (so direct guest
    // CPU writes between draws without barriers are never missed); within a single draw/dispatch
    // call we always deduplicate repeated bindings of the same texture across groups/array slots.
    if (!device_.options().texture_sync_generation) {
        tex_sync_dedup_.clear();
    }
    for (size_t g = 0; g < layout->groups.size(); ++g) {
        const StateBridgeDevice::GroupLayoutRecord& group = *layout->groups[g];
        if (group.runtime_owned) {
            continue;  // G66 mesh output group: bound by the caller
        }
        uint32_t bind_group_id = 0;
        std::array<uint32_t, 12> stack_offsets{};
        uint32_t offset_count = 0;
        std::vector<uint32_t> heap_offsets;
        d3d::CachedBindGroup* cached = nullptr;
        uint64_t member = 0;                // the cache entry bound (BoundGroup::member)
        size_t memory_index = ~size_t{0};  // its memory_groups_ entry
        bool was_emitted = false;
        auto retire_bg_id = [&](uint32_t id) {
            device_.bind_group_budget().untrack(id, /*was_evicted=*/false);
            redirects_.erase(id);
            cl_hot_.forget_bg(id);
            if (device_.is_device_shared_mode()) {
                device_.defer_destroy_resource(id);
            } else {
                bind_group_trace::note_retire(id);
                bind_group_trace::note_destroy_emitted(id);
                encoder_.destroy_resource(id);
            }
        };
        if (group.entries.empty()) {
            auto it = empty_bind_groups_.find(group.id);
            if (it == empty_bind_groups_.end()) {
                device_.ensure_layout_emitted(layout, encoder_);
                GpuCreateBindGroup2Payload header{};
                header.id = device_.allocate_id();
                header.layout_id = group.id;
                encoder_.emit_packet(GpuOpcode::CreateBindGroup2, &header, sizeof(header));
                track_and_pin_budget_bind_group_locked(header.id);
                ++stats_.bind_groups_created;
                ++stats_.bind_groups_empty_created;
                it = empty_bind_groups_.emplace(group.id, header.id).first;
            }
            bind_group_id = it->second;
            note_recorded_resource(bind_group_id);
            pin_budget_bind_group_locked(bind_group_id);
        } else {
            const uint64_t heap_misses_before = bind_groups_.heap_index_misses();
            const uint64_t cb_misses_before = bind_groups_.cb_index_misses();
            const uint64_t hits_before = bind_groups_.hits();
            const uint64_t misses_before = bind_groups_.misses();
            const d3d::BindGroupCache::MissReasons reasons_before = bind_groups_.miss_reasons();
            d3d::BindGroupLookup lookup;
            bool retired_was_stale = false;
            {
                BuildingBridgeGuard guard(this);
                lookup = bind_groups_.get_or_build(
                    root_args_, bind_point, plans[g], group.id, &StateBridgeDevice::gpu_va_trampoline, &device_);
                if (lookup.status == d3d::Status::Ok && lookup.bind_group != nullptr && !lookup.rebuilt &&
                    lookup.bind_group->gpu_id != 0 && binds_retired(lookup.bind_group)) {
                    // G66 (#691): defense-in-depth fallback if a cached entry still names a retired
                    // resource: rebuild it from the descriptors and retire the old bind group.
                    retired_was_stale = true;
                    const uint32_t old_id = bind_groups_.erase(lookup.bind_group);
                    lookup = bind_groups_.get_or_build(root_args_, bind_point, plans[g], group.id,
                                                       &StateBridgeDevice::gpu_va_trampoline, &device_);
                    if (lookup.retired_gpu_id == 0) {
                        lookup.retired_gpu_id = old_id;
                    } else if (old_id != 0 && release_bind_group_locked(old_id, false, nullptr)) {
                        retire_bg_id(old_id);
                    }
                    ++stats_.bind_groups_resource_retired;
                }
            }
            if (lookup.status == d3d::Status::Ok && lookup.bind_group != nullptr && lookup.rebuilt &&
                invalidated_key_hashes_.erase(lookup.bind_group->key_hash) != 0) {
                ++stats_.bind_groups_resource_retired;
            }
            stats_.bind_group_cache_hits += bind_groups_.hits() - hits_before;
            stats_.bind_group_cache_misses += bind_groups_.misses() - misses_before;
            stats_.heap_index_misses += bind_groups_.heap_index_misses() - heap_misses_before;
            stats_.cb_index_misses += bind_groups_.cb_index_misses() - cb_misses_before;
            if (bind_groups_.misses() != misses_before) {
                const d3d::BindGroupCache::MissReasons& r = bind_groups_.miss_reasons();
                stats_.bg_miss_first += r.first - reasons_before.first;
                stats_.bg_miss_plan += r.plan - reasons_before.plan;
                stats_.bg_miss_table += r.table - reasons_before.table;
                stats_.bg_miss_root_view += r.root_view - reasons_before.root_view;
                stats_.bg_miss_heap_index += r.heap_index - reasons_before.heap_index;
                stats_.bg_miss_only_table += r.only_table - reasons_before.only_table;
                stats_.bg_miss_only_root_view += r.only_root_view - reasons_before.only_root_view;
                stats_.bg_miss_content += r.content - reasons_before.content;
            }
            if (lookup.status != d3d::Status::Ok || lookup.bind_group == nullptr) {
                drain_invalidations_locked(/*include_budget_evictions=*/false);
                diagnostics_ |= lookup.status == d3d::Status::RootArgumentNotSet ? BridgeDiag::RootArgumentNotSet
                                                                                  : BridgeDiag::BindGroupBuildFailed;
                return false;
            }
            cached = lookup.bind_group;
            if (slot_trace_draw_ && bind_point == d3d::BindPoint::Graphics) {
                trace_slots(bind_point, g, plans[g], *cached);
            }
            if (lookup.rebuilt || cached->gpu_id == 0) {
                was_emitted = true;
                device_.ensure_layout_emitted(layout, encoder_);
                const bool emitted = emit_bind_group(bind_point, group, cached, shared_plans, g);
                if (lookup.retired_gpu_id != 0) {
                    warm_evict_scratch_.clear();
                    if (release_bind_group_locked(lookup.retired_gpu_id, !retired_was_stale, &warm_evict_scratch_)) {
                        retire_bg_id(lookup.retired_gpu_id);
                    }
                    for (const uint32_t wid : warm_evict_scratch_) {
                        device_.defer_destroy_resource(wid);
                    }
                    warm_evict_scratch_.clear();
                    ++stats_.bind_groups_retired;
                }
                if (!emitted) {
                    drain_invalidations_locked(/*include_budget_evictions=*/false);
                    return false;
                }
            } else if (relocations_moved(cached)) {
                was_emitted = true;
                const uint32_t old_id = cached->gpu_id;
                device_.ensure_layout_emitted(layout, encoder_);
                if (!emit_bind_group(bind_point, group, cached, shared_plans, g)) {
                    drain_invalidations_locked(/*include_budget_evictions=*/false);
                    return false;
                }
                if (release_bind_group_locked(old_id, false, nullptr)) {
                    retire_bg_id(old_id);
                }
                ++stats_.bind_groups_relocation_moved;
            } else if (residency_changed(cached)) {
                was_emitted = true;
                const uint32_t old_id = cached->gpu_id;
                device_.ensure_layout_emitted(layout, encoder_);
                if (!emit_bind_group(bind_point, group, cached, shared_plans, g)) {
                    drain_invalidations_locked(/*include_budget_evictions=*/false);
                    return false;
                }
                if (release_bind_group_locked(old_id, false, nullptr)) {
                    retire_bg_id(old_id);
                }
                ++stats_.bind_groups_residency_changed;
            }
            if (group.hot_meta.has_srv_textures()) {
                sync_bound_textures(group, *cached, encoder_, &tex_sync_dedup_);
            }
            bind_group_id = cached->gpu_id;
            member = cached->from_memory ? (cached->key_hash != 0 ? cached->key_hash : 1u) : 0u;
            if (cached->from_memory) {
                memory_index = note_memory_group(group, shared_plans, g, *cached, kNoPacket);  // this entry's
            }
            const uint64_t bg_key = group.hot_meta.has_rw_storage_buffers() ? cached->key_hash : 0ull;
            note_bind_group_used_locked(*cached, bind_group_id, bg_key, /*allow_dedup=*/!was_emitted);
            pin_budget_bind_group_locked(bind_group_id);
            if (bind_group_hot_meta::collect_dynamic_offsets(
                    group.hot_meta, group.entries, *cached,
                    [&](uint32_t param, uint32_t dword_off) {
                        return upload_root_constants(bind_point, param, dword_off, /*defer_flush=*/true);
                    },
                    &stack_offsets, &offset_count, &heap_offsets) &&
                !device_.options().elide_unused_dynamic_state) {
                ring_coalescer_.flush(encoder_);
            }
        }
        if (cached != nullptr && cached->null_entries != 0) {
            (plans[g].unresolved_count() != 0 ? null_unresolved : null_empty) = true;
            if (plans[g].unresolved_count() != 0) {
                last_unresolved_detail_ = &plans[g].unresolved_detail();
                null_unresolved_reason_mask |= plans[g].unresolved_reason_mask();
            }
        }
        BoundGroup& b = (*bound)[g];
        const bool trace_writes = writer_trace::global().enabled() || dyn_heap::enabled();
        const auto& is_home = device_.options().relocation_home;
        const bool has_ext_home = static_cast<bool>(is_home) && static_cast<bool>(device_.options().storage_home_range);
        const bool has_pool_home = device_.storage_home_reloc().live_count() != 0u;
        const bool is_compute_stage = !track_usage;
        const bool want_compute_scan = is_compute_stage && (trace_writes || dispatch_clamp_batch_.open());
        const uint32_t* offsets_ptr = heap_offsets.empty() ? stack_offsets.data() : heap_offsets.data();
        const bool same_dyn = b.same_offsets(offsets_ptr, offset_count);
        bind_group_hot_meta::populate_bound_group_meta<BoundGroup, WrittenTexture>(
            b, bind_group_id, member, was_emitted || !same_dyn, group.hot_meta, group.entries, cached,
            trace_writes, want_compute_scan, has_ext_home, has_pool_home, is_compute_stage,
            [this](uint32_t id) { return device_.buffer_allocated_size(id); },
            [&is_home](uint32_t id) { return is_home(id); },
            [this](uint32_t id) { return device_.storage_home_reloc().is_pool_home(id); });
        if (b.bind_group_id != bind_group_id || !same_dyn || b.member != member) {
            const GpuSetBindGroup2Payload header{static_cast<uint32_t>(g), bind_group_id, offset_count, 0u};
            const size_t at = encoder_.size();
            if (offset_count == 0) {
                encoder_.emit_pod(GpuOpcode::SetBindGroup2, header);
            } else {
                encoder_.emit_pod_with_tail(GpuOpcode::SetBindGroup2, header, offsets_ptr,
                                            static_cast<uint32_t>(offset_count * sizeof(uint32_t)));
            }
            b.bind_group_id = bind_group_id;
            b.assign_offsets(offsets_ptr, offset_count);
            b.member = member;
            if (memory_index < memory_groups_.size()) {
                memory_groups_[memory_index].set_offsets.push_back(
                    at + sizeof(GpuPacketHeader) + offsetof(GpuSetBindGroup2Payload, bind_group_id));
            }
        }
        if (track_usage && cached != nullptr && scoped_bind_groups_.insert(bind_group_id).second) {
            for (size_t i = 0; i < cached->entries.size(); ++i) {
                add_usage(cached->entries[i], group.joins[i]);
            }
        }
        // Drain any re-entrant correctness invalidation that arrived while building this group;
        // budget evictions stay deferred until Close/Reset/Present (or safety valve >= 1024).
        drain_invalidations_locked(/*include_budget_evictions=*/false);
    }
    if (null_unresolved) {
        last_unresolved_reason_mask_ = null_unresolved_reason_mask;
    }
    stats_.null_bound_unresolved += null_unresolved ? 1u : 0u;
    stats_.null_bound_empty += null_empty ? 1u : 0u;
    cache_lock.unlock();
    if (device_.bind_group_budget().over_limit()) {
        device_.enforce_bind_group_budget(nullptr);
    }
    return true;
}

// ---- Work ----

bool CommandListBridge::prepare_ro_pack(d3d::BindPoint bind_point,
                                        StateBridgeDevice::PipelineLayoutRecord* layout,
                                        const d3d::BindGroupPlan* ro_pack_plan,
                                        bool end_open_render_pass,
                                        ro_pack::Slice* out_slice,
                                        ro_pack_direct::Bindings* out_direct) {
    if (layout == nullptr || !layout->ro_pack || out_slice == nullptr) {
        return false;
    }
    device_.ensure_layout_emitted(layout, encoder_);
    const size_t entry_count = layout->ro_pack_entries.size();
    ro_pack_resolved_scratch_.assign(entry_count, ro_pack::ResolvedEntry{}); ro_pack_strides_.assign(entry_count, 0u);

    auto map_entry = [&](size_t idx, const d3d::BindGroupEntry& e) -> ro_pack::ResolvedEntry {
        const GpuBindGroupLayoutEntry& le = layout->ro_pack_entries[idx].entry;
        const bool is_uniform = le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        if (e.kind == d3d::BindResourceKind::RootConstants) {
            const uint32_t dyn_off = upload_root_constants(bind_point, e.root_parameter_index, e.root_constants_dword_offset, /*defer_flush=*/true);
            const uint32_t ring_id = device_.ensure_root_constant_ring(encoder_);
            const std::span<const uint32_t> vals = root_args_.root_constants(bind_point, e.root_parameter_index);
            const uint32_t rem = vals.size() > e.root_constants_dword_offset ? static_cast<uint32_t>(vals.size() - e.root_constants_dword_offset) : 0u;
            const uint32_t bytes = align_up(std::max<uint32_t>(rem * 4u, 1u), kRootConstantAlignment);
            return ro_pack::ResolvedEntry{ring_id, dyn_off, bytes};
        }
        if (e.kind == d3d::BindResourceKind::Buffer) {
            if (e.resource_id == 0 || device_.retired(e.resource_id)) {
                return {};
            }
            const uint64_t allocated = device_.buffer_allocated_size(e.resource_id);
            uint64_t src_bytes = 0;
            if (allocated != 0) {
                if (e.offset >= allocated) {
                    return {};  // out-of-bounds offset -> zero-len entry
                }
                const uint64_t room = allocated - e.offset;
                if (e.size != 0) {
                    src_bytes = std::min<uint64_t>(e.size, room);
                } else if (is_uniform) {
                    const uint64_t block = le.min_binding_size != 0
                                               ? ro_pack::align_up_u64(le.min_binding_size, 16ull)
                                               : kMaxUniformBindingSize;
                    src_bytes = std::min<uint64_t>({room, block, kMaxUniformBindingSize});
                } else {
                    src_bytes = room;  // no view size: build_pack_plan caps (and counts) it
                }
            } else {
                src_bytes = e.size;
            }
            // #2419: unwrap relocated storage_home entries back to their live GPU real_id so ro_pack
            // copies fresh GPU-written data instead of stale CPU homes.
            const auto& is_home = device_.options().relocation_home;
            const auto& range_of = device_.options().storage_home_range;
            if (is_home && range_of && is_home(e.resource_id)) {
                uint64_t va = 0, home_sz = 0;
                d3d::GpuVaResolution res{};
                if (range_of(e.resource_id, e.offset, &va, &home_sz) && device_.resolve_gpu_va(va, &res) &&
                    res.resource_id != 0 && res.offset < res.resource_size && !device_.retired(res.resource_id)) {
                    const uint64_t real_room = res.resource_size - res.offset;
                    return ro_pack::ResolvedEntry{res.resource_id, res.offset,
                                                  src_bytes != 0 ? std::min(src_bytes, real_room) : real_room};
                }
            }
            return ro_pack::ResolvedEntry{e.resource_id, e.offset, src_bytes};
        }
        return {};
    };

    if (entry_count != 0 && ro_pack_plan != nullptr) {
        const uint64_t cache_key = 0x524f504b00000000ull | uint64_t{layout->id};
        d3d::BindGroupLookup lookup;
        {
            BuildingBridgeGuard guard(this);
            lookup = ro_pack_resolve_cache_.get_or_build(
                root_args_, bind_point, *ro_pack_plan, cache_key, &StateBridgeDevice::gpu_va_trampoline, &device_);
        }
        if (lookup.status == d3d::Status::Ok && lookup.bind_group != nullptr) {
            const size_t n = std::min(entry_count, lookup.bind_group->entries.size());
            for (size_t k = 0; k < n; ++k) {
                ro_pack_resolved_scratch_[k] = map_entry(k, lookup.bind_group->entries[k]); ro_pack_strides_[k] = sbuf_stride::entry_stride(lookup.bind_group->entries[k]);
            }
        } else if (lookup.status == d3d::Status::RootArgumentNotSet) {
            // Partial root arguments bound: resolve set parameters individually; unset slots stay (0, 0).
            const d3d::DescriptorSlotSource* slot_source = device_.options().slot_source;
            const std::vector<d3d::PlanEntry>& plan_entries = ro_pack_plan->entries();
            const size_t n = std::min(entry_count, plan_entries.size());
            for (size_t k = 0; k < n; ++k) {
                const d3d::PlanEntry& pe = plan_entries[k];
                if (pe.root_parameter_index == d3d::kNoIndex) {
                    continue;
                }
                const d3d::RootArgument& arg = root_args_.argument(bind_point, pe.root_parameter_index);
                if (!arg.is_set) {
                    continue;
                }
                d3d::BindGroupEntry be{};
                be.binding = static_cast<uint32_t>(k);
                if (pe.source == d3d::PlanSource::RootConstants) {
                    be.kind = d3d::BindResourceKind::RootConstants;
                    be.root_parameter_index = pe.root_parameter_index;
                } else if (pe.source == d3d::PlanSource::RootDescriptor) {
                    d3d::GpuVaResolution res{};
                    if (arg.gpu_address != 0 && device_.resolve_gpu_va(arg.gpu_address, &res)) {
                        be.kind = d3d::BindResourceKind::Buffer;
                        be.resource_id = res.resource_id;
                        be.offset = res.offset;
                        be.size = 0;
                    } else if (arg.gpu_address != 0) {
                        RawRootStorageBinding sb{};
                        if (try_relocate_raw_root_storage(arg.gpu_address, device_.options(), &sb)) {
                            be.kind = d3d::BindResourceKind::Buffer;
                            be.resource_id = sb.buffer_id;
                            be.offset = sb.bind_offset;
                            be.size = sb.bind_size;
                        }
                    }
                } else if (pe.source == d3d::PlanSource::DescriptorTable && arg.heap != nullptr) {
                    const uint64_t slot64 = uint64_t{arg.base_index} + pe.table_offset;
                    if (slot64 < arg.heap->capacity()) {
                        const uint32_t slot = static_cast<uint32_t>(slot64);
                        d3d::ViewDescriptor v{};
                        if (slot_source != nullptr && slot_source->reads(*arg.heap)) {
                            v = slot_source->view(*arg.heap, slot, pe.register_class);
                        } else if (const d3d::ViewDescriptor* vp = arg.heap->view(slot); vp != nullptr) {
                            v = *vp;
                        }
                        if (v.kind == d3d::DescriptorKind::Cbv) {
                            if (v.resource_id != 0) {
                                be.kind = d3d::BindResourceKind::Buffer;
                                be.resource_id = v.resource_id;
                                be.offset = v.counter_offset_in_bytes;
                                be.size = v.num_elements_or_size;
                            } else if (v.first_element_or_address != 0) {
                                d3d::GpuVaResolution res{};
                                if (device_.resolve_gpu_va(v.first_element_or_address, &res)) {
                                    be.kind = d3d::BindResourceKind::Buffer;
                                    be.resource_id = res.resource_id;
                                    be.offset = res.offset;
                                    be.size = v.num_elements_or_size;
                                }
                            }
                        } else if ((v.kind == d3d::DescriptorKind::Srv || v.kind == d3d::DescriptorKind::Uav) &&
                                   v.dimension == d3d::ViewDimension::Buffer && v.resource_id != 0) {
                            const uint64_t elem_bytes =
                                v.structure_byte_stride != 0
                                    ? uint64_t{v.structure_byte_stride}
                                    : ((v.flags & d3d::BufferViewFlags::Raw) != 0 ? 4ull : 4ull);
                            be.kind = d3d::BindResourceKind::Buffer;
                            be.resource_id = v.resource_id;
                            be.offset = v.first_element_or_address * elem_bytes;
                            be.size = uint64_t{v.num_elements_or_size} * elem_bytes;
                        }
                    }
                }
                ro_pack_resolved_scratch_[k] = map_entry(k, be); ro_pack_strides_[k] = sbuf_stride::entry_stride(be);
            }
        }
    }

    // Direct alternates take the largest views in place; the rest are packed (ro_pack_direct.h).
    const uint32_t direct_n = out_direct != nullptr ? layout->ro_pack_direct : 0u;
    ro_pack_direct::build_plan(ro_pack_resolved_scratch_, direct_n, ro_pack::entry_cap_bytes(),
                               ro_pack::set_cap_bytes(device_.options().ro_pack_pool.max_slab_bytes),
                               &ro_direct_scratch_, &ro_pack_plan_scratch_, out_direct);
    bool wrapped = false;
    // #2419 ro_pack_reuse.h: a cached slice; its copies become a segment the submit may leave out.
    ro_pack_reuse::Placement reuse{};
    const bool cached = ro_pack_reuse::enabled() && device_.ro_pack_reuse_place(ro_pack_plan_scratch_, encoder_, &reuse);
    const ro_pack::Slice slice =
        cached ? ro_pack::Slice{reuse.buffer_id, reuse.offset, reuse.size}
               : device_.ro_pack_allocate_slice(ro_pack_plan_scratch_.total_bytes, encoder_, &wrapped);
    if (!slice.valid()) {
        return false;
    }
    ro_pack::populate_slice_offsets(&ro_pack_plan_scratch_, slice);
    ro_pack_direct::fill_unused(out_direct, direct_n, slice);

    const StateBridgeDevice::RoPackCopyPipeline copy_pass = device_.ro_pack_copy_pipeline(encoder_);
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t hdr_copy_bg =
        device_.ro_pack_copy_group(copy_pass, params_ring, params_ring, slice.buffer_id, encoder_);
    thread_local std::vector<uint32_t> copy_bgs;  // a segment holds no object create: resolved first
    thread_local std::vector<std::pair<size_t, size_t>> copy_ranges;  // each copy's packets in the segment
    copy_bgs.clear();
    for (const ro_pack::CopyOp& op : ro_pack_plan_scratch_.copies) {
        copy_bgs.push_back(cached && !ro_pack::copy_as_packet(op)
                               ? device_.ro_pack_copy_group(copy_pass, params_ring, op.src_buffer_id, op.dst_buffer_id,
                                                            encoder_)
                               : 0u);
    }
    if (cached) {
        copy_params_.clear();  // params slots written in a segment are not reused outside it, nor before
        ring_coalescer_.flush(encoder_);  // never flush an earlier root-constant write inside a skippable segment
    }

    // WebGPU pass rule: header and entry copy compute passes MUST run strictly outside any open render pass.
    // Close right before `segment_begin` so creates and ring flushes stay before EndRenderPass for split elision.
    size_t split_end_begin = 0, split_end_end = 0;
    if (end_open_render_pass && render_pass_open_) {
        split_end_begin = encoder_.size();
        clamp_batch_.close();
        tracker_.flush_pending_clears();
        tracker_.end_render_pass();
        drain_events();
        split_end_end = encoder_.size();
    }
    if (cached) {
        encoder_.break_merge();
    }
    const size_t segment_begin = encoder_.size();
    bool copy_dispatched = emit_coalesced_header_copy(
        encoder_, ring_coalescer_, cached, copy_pass.pipeline, hdr_copy_bg, params_ring,
        device_.options().root_constant_ring_bytes, [this](uint32_t bytes) { return allocate_ring(bytes); },
        slice.buffer_id, slice.byte_offset, ro_pack_plan_scratch_.header_words, ro_pack::kMinSliceBytes / 4u);
    const size_t header_end = encoder_.size();

    ro_pack_pin_scratch_.clear();
    ro_pack_pin_scratch_.push_back(slice.buffer_id);
    ro_pack_pin_scratch_.push_back(params_ring);
    ro_pack_pin_scratch_.push_back(hdr_copy_bg);
    for (const ro_pack::CopyOp& op : ro_pack_plan_scratch_.copies) {
        if (op.word_len != 0u) {
            ro_pack_pin_scratch_.push_back(op.src_buffer_id);  // CopyBuffer packets get no bind_group call
        }
    }
    // #2419: the copies' params go up as one WriteBuffer per run of adjacent ring slots, and the copy
    // pipeline is set once for the run (was WriteBuffer + SetComputePipeline per copy).
    copy_dispatched |= copy_params_.emit_batch(
        encoder_, [this](uint32_t bytes) { return allocate_ring(bytes); }, copy_pass.pipeline, params_ring,
        kRootConstantAlignment, ro_pack_plan_scratch_.copies, [&](const ro_pack::CopyOp& op) {
            const uint32_t copy_bg =
                cached ? copy_bgs[&op - ro_pack_plan_scratch_.copies.data()]
                       : device_.ro_pack_copy_group(copy_pass, params_ring, op.src_buffer_id, op.dst_buffer_id, encoder_);
            ro_pack_pin_scratch_.push_back(copy_bg);
            return copy_bg;
        },
        cached ? &copy_ranges : nullptr);
    if (cached) {
        copy_params_.clear();
        ro_pack_segments_.add(segment_begin, header_end, encoder_.size(), reuse, ro_pack_plan_scratch_, copy_ranges);
        if (split_end_end > split_end_begin && split_end_end - split_end_begin == sizeof(GpuPacketHeader)) {
            ro_pack_segments_.segs.back().split_end_begin = split_end_begin;
            ro_pack_segments_.segs.back().split_end_end = split_end_end;
        }
    }
    for (uint32_t j = 0; out_direct != nullptr && j < out_direct->count; ++j) {
        ro_pack_pin_scratch_.push_back(out_direct->b[j].buffer_id);
    }
    // Copies that all went out as CopyBuffer packets leave an open compute pass's state alone: the
    // consumer ends the pass around the run and reopens it with the same pipeline and bind groups 0..3
    // (wgpu_pass_buffer_copy_ops.js), so what is tracked as bound still is and the dispatch that
    // follows sets only what it changes.
    if (end_open_render_pass || !compute_pass_valid_ || copy_dispatched) {
        compute_pipeline_bound_ = 0;
        if (end_open_render_pass || !compute_pass_valid_ || compute_groups_.empty()) {
            compute_groups_.clear();
            compute_pass_valid_ = false;
        } else {
            // The copies ran in the open compute pass and bound only group 0: the pass keeps the stage's
            // other groups (WebGPU keeps bind groups across SetPipeline), so only group 0 is set again.
            compute_groups_[0].bind_group_id = 0;
            compute_groups_[0].clear_offsets();
            compute_groups_[0].member = 0;
        }
    }
    note_recorded_resources(ro_pack_pin_scratch_);
    ro_pack::note_plan(ro_pack_plan_scratch_);

    ++stats_.ro_pack_dispatches;
    stats_.ro_pack_copies += ro_pack_plan_scratch_.copies.size();
    stats_.ro_pack_zero_entries += ro_pack_plan_scratch_.zero_entries;
    stats_.ro_pack_pool_wraps += wrapped ? 1u : 0u;
    *out_slice = slice;
    return true;
}

bool CommandListBridge::prepare_st_spill(d3d::BindPoint bind_point,
                                         StateBridgeDevice::PipelineLayoutRecord* layout,
                                         const d3d::BindGroupPlan* st_spill_plan,
                                         st_spill::Slice* out_slice,
                                         uint64_t shader_hash) {
    pending_st_spill_active_ = false;
    pending_st_spill_slice_ = {};
    if (layout == nullptr || !layout->st_spill || out_slice == nullptr) {
        return false;
    }
    device_.ensure_layout_emitted(layout, encoder_);
    const size_t entry_count = layout->st_spill_entries.size();
    st_spill_resolved_scratch_.assign(entry_count, st_spill::ResolvedTarget{});

    const uint32_t features = device_.options().features;
    auto map_entry = [&](size_t idx, const d3d::BindGroupEntry& e) -> st_spill::ResolvedTarget {
        if (e.kind != d3d::BindResourceKind::TextureView || e.resource_id == 0 || device_.retired(e.resource_id)) {
            return {};
        }
        TextureInfo info{};
        if (!device_.texture_info(e.resource_id, &info) || info.sample_count > 1) {
            return {};
        }
        const GpuBindGroupLayoutEntry& le = layout->st_spill_entries[idx].entry;
        const bool want_3d = le.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
        const bool tex_3d = info.dimension == GpuTextureDimension::Dim3D;
        if (want_3d != tex_3d || (!want_3d && info.dimension != GpuTextureDimension::Dim2D)) {
            return {};
        }
        const GpuTextureViewDesc view = texture_view_desc(e.view);
        const uint32_t mip = view.base_mip_level;
        if (mip >= std::max(info.mip_levels, 1u)) {
            return {};
        }
        const uint32_t layers = tex_3d ? 1u : std::max(info.depth_or_array_size, 1u);
        const uint32_t base_layer = tex_3d ? 0u : view.base_array_layer;
        if (!tex_3d && base_layer >= layers) {
            return {};
        }
        const uint32_t width = mip_extent(info.width, mip);
        const uint32_t height = mip_extent(info.height, mip);
        const uint32_t depth = tex_3d ? mip_extent(info.depth_or_array_size, mip) : 1u;
        if (width == 0 || height == 0 || depth == 0) {
            return {};
        }

        const uint8_t own = static_cast<uint8_t>(host_texture_format(info, features));
        const uint32_t stage_vis = le.visibility != 0 ? le.visibility : GpuShaderStageBits::Compute;
        auto maybe_note_st_spill_hint = [&](uint8_t actual_fmt, bool depth, bool stencil) {
            const uint8_t recommended = recommended_storage_hint_format(info.format, actual_fmt, depth, stencil);
            if (recommended != 0 && le.storage_format != recommended) {
                record_storage_format_hint(StorageFormatHintKind::FormatMismatch, shader_hash, stage_vis,
                                           st_spill::kBindGroup, le.binding, info.format, actual_fmt,
                                           le.storage_format, depth, stencil);
            }
        };
        const bool depth_texture =
            is_depth_stencil_format(info.format) || device_.is_depth_resource(e.resource_id);
        if (depth_texture) {
            const StSpillDepthTwinPlan dp = plan_st_spill_depth_twin(
                info.format, info.created_format, view.aspect, le.storage_format, tex_3d, features);
            if (dp.supported) {
                maybe_note_st_spill_hint(dp.depth_format != 0 ? dp.depth_format : own, true, dp.stencil);
                st_spill::ResolvedTarget t{};
                t.texture_id = e.resource_id;
                t.intermediate_texture_id =
                    device_.intermediate_storage_texture(e.resource_id, info, dp.twin_format, encoder_, dp.stencil, mip);
                t.width = width;
                t.height = height;
                t.depth = 1u;
                t.mip = mip;
                t.base_layer = base_layer;
                t.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
                t.scatter_format = dp.twin_format;
                t.target_format = dp.depth_format;
                t.depth_twin = true;
                t.stencil_twin = dp.stencil;
                t.depth_unorm16 = dp.depth_unorm16;
                ++(dp.stencil ? stats_.stencil_twin_bindings : stats_.depth_twin_bindings);
                return t;
            }
            ++stats_.storage_views_depth_untwinned;
            diagnostics_ |= BridgeDiag::StorageViewNoUsage;
            ++stats_.storage_views_without_usage;
            record_storage_format_hint(StorageFormatHintKind::DepthUntwinned, shader_hash, stage_vis,
                                       st_spill::kBindGroup, le.binding, info.format,
                                       dp.depth_format != 0 ? dp.depth_format : own, le.storage_format, true,
                                       dp.stencil);
            return {};
        }

        // Fast path: native storage-writable texture -> scatter directly into its native view.
        if (info.storage && st_spill::is_native_storage_writable_format(own, features)) {
            maybe_note_st_spill_hint(own, false, false);
            st_spill::ResolvedTarget t{};
            t.texture_id = e.resource_id;
            t.width = width;
            t.height = height;
            t.depth = depth;
            t.mip = mip;
            t.base_layer = base_layer;
            t.view_dimension = static_cast<uint8_t>(tex_3d ? GpuTextureViewDimension::Dim3D
                                                           : GpuTextureViewDimension::Dim2D);
            t.scatter_format = own;
            t.target_format = own;
            t.needs_render_out = false;
            return t;
        }

        // Lossless fallback for non-storage-writable renderable 2D formats (rg11b10ufloat,
        // *-srgb, bgra8unorm without bgra8unorm-storage, rgb10a2unorm/r16float without tier1):
        // preserve unwritten texels via pre-copy into a lossless core storage intermediate,
        // scatter dirty texels into it, and blit back through `emit_storage_render_out`.
        if (!tex_3d && info.render_target) {
            uint8_t target_format = own;
            if (is_srgb_format(static_cast<pso::WgpuTextureFormat>(target_format))) {
                const pso::WgpuTextureFormat lin =
                    pso::srgb_sibling(static_cast<pso::WgpuTextureFormat>(target_format));
                if (lin != pso::WgpuTextureFormat::Undefined) {
                    target_format = static_cast<uint8_t>(lin);
                }
            }
            if (renderable_color_storage_fallback(target_format, features)) {
                maybe_note_st_spill_hint(target_format, false, false);
                uint8_t inter_format = le.storage_format;
                if (inter_format == 0 || is_lossy_float_storage_redirect(target_format, inter_format) ||
                    !storage_redirect_formats_compatible(target_format, inter_format, features, true)) {
                    inter_format = preferred_storage_intermediate_format(target_format);
                }
                if (storage_redirect_formats_compatible(target_format, inter_format, features,
                                                        /*allow_render_copy_out=*/true)) {
                    const uint32_t inter_id =
                        device_.intermediate_storage_texture(e.resource_id, info, inter_format, encoder_, false, mip);
                    st_spill::ResolvedTarget t{};
                    t.texture_id = e.resource_id;
                    t.intermediate_texture_id = inter_id;
                    t.width = width;
                    t.height = height;
                    t.depth = 1u;
                    t.mip = mip;
                    t.base_layer = base_layer;
                    t.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
                    t.scatter_format = inter_format;
                    t.target_format = target_format;
                    t.needs_render_out = true;
                    return t;
                }
            }
        }

        maybe_note_st_spill_hint(own, false, false);
        diagnostics_ |= BridgeDiag::StorageViewNoUsage;
        ++stats_.storage_views_without_usage;
        return {};
    };

    if (entry_count != 0 && st_spill_plan != nullptr) {
        const uint64_t cache_key = 0x5354535000000000ull | uint64_t{layout->id};
        d3d::BindGroupLookup lookup;
        {
            BuildingBridgeGuard guard(this);
            lookup = st_spill_resolve_cache_.get_or_build(
                root_args_, bind_point, *st_spill_plan, cache_key, &StateBridgeDevice::gpu_va_trampoline, &device_);
        }
        if (lookup.status == d3d::Status::Ok && lookup.bind_group != nullptr) {
            const size_t n = std::min(entry_count, lookup.bind_group->entries.size());
            for (size_t k = 0; k < n; ++k) {
                st_spill_resolved_scratch_[k] = map_entry(k, lookup.bind_group->entries[k]);
            }
        } else if (lookup.status == d3d::Status::RootArgumentNotSet) {
            // Partial root arguments bound: resolve set parameters individually; unset slots stay zero-dim.
            const d3d::DescriptorSlotSource* slot_source = device_.options().slot_source;
            const std::vector<d3d::PlanEntry>& plan_entries = st_spill_plan->entries();
            const size_t n = std::min(entry_count, plan_entries.size());
            for (size_t k = 0; k < n; ++k) {
                const d3d::PlanEntry& pe = plan_entries[k];
                if (pe.root_parameter_index == d3d::kNoIndex) {
                    continue;
                }
                const d3d::RootArgument& arg = root_args_.argument(bind_point, pe.root_parameter_index);
                if (!arg.is_set) {
                    continue;
                }
                d3d::BindGroupEntry be{};
                be.binding = static_cast<uint32_t>(k);
                if (pe.source == d3d::PlanSource::DescriptorTable && arg.heap != nullptr) {
                    const uint64_t slot64 = uint64_t{arg.base_index} + pe.table_offset;
                    if (slot64 < arg.heap->capacity()) {
                        const uint32_t slot = static_cast<uint32_t>(slot64);
                        d3d::ViewDescriptor v{};
                        if (slot_source != nullptr && slot_source->reads(*arg.heap)) {
                            v = slot_source->view(*arg.heap, slot, pe.register_class);
                        } else if (const d3d::ViewDescriptor* vp = arg.heap->view(slot); vp != nullptr) {
                            v = *vp;
                        }
                        if ((v.kind == d3d::DescriptorKind::Uav || v.kind == d3d::DescriptorKind::Srv) &&
                            v.dimension != d3d::ViewDimension::Buffer && v.resource_id != 0) {
                            be.kind = d3d::BindResourceKind::TextureView;
                            be.resource_id = v.resource_id;
                            be.view = v;
                        }
                    }
                }
                st_spill_resolved_scratch_[k] = map_entry(k, be);
            }
        }
    }

    st_spill::build_spill_plan(st_spill_resolved_scratch_, &st_spill_plan_scratch_, st_spill::kDefaultMaxEntryBytes,
                               device_.options().st_spill_pool.max_slab_bytes);
    bool wrapped = false;
    const st_spill::Slice slice =
        device_.st_spill_allocate_slice(st_spill_plan_scratch_.total_bytes, encoder_, &wrapped);
    if (!slice.valid()) {
        return false;
    }

    st_spill_pin_scratch_.clear();
    st_spill_pin_scratch_.push_back(slice.buffer_id);
    const StateBridgeDevice::RoPackCopyPipeline copy_pass = device_.ro_pack_copy_pipeline(encoder_);
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t hdr_copy_bg =
        device_.ro_pack_copy_group(copy_pass, params_ring, params_ring, slice.buffer_id, encoder_);
    emit_coalesced_header_copy(
        encoder_, ring_coalescer_, /*skippable_segment=*/false, copy_pass.pipeline, hdr_copy_bg, params_ring,
        device_.options().root_constant_ring_bytes, [this](uint32_t bytes) { return allocate_ring(bytes); },
        slice.buffer_id, slice.byte_offset, st_spill_plan_scratch_.header_words, st_spill::kHeaderWordsPerSlot);
    st_spill_pin_scratch_.push_back(params_ring);
    st_spill_pin_scratch_.push_back(hdr_copy_bg);

    // Always clear dirty bitmasks on the GPU compute path in command-stream order (never via
    // out-of-order queue.WriteBuffer) so stale spill metadata can never leak across passes,
    // slab wraps, or re-executed command lists.
    if (st_spill_plan_scratch_.total_dirty_words != 0u) {
        const StateBridgeDevice::StSpillPipeline clear_pass = device_.st_spill_clear_pipeline(encoder_);
        const uint32_t params_off = allocate_ring(sizeof(st_spill::ClearPassParams));
        const uint32_t clear_bg =
            device_.st_spill_clear_group(clear_pass, params_ring, slice.buffer_id, encoder_);
        const uint32_t abs_dirty_word_off =
            static_cast<uint32_t>(slice.byte_offset / 4ull) + st_spill_plan_scratch_.dirty_start_word;
        st_spill::emit_clear_dispatch(encoder_, clear_pass.pipeline, clear_bg, params_ring, params_off,
                                      abs_dirty_word_off, st_spill_plan_scratch_.total_dirty_words);
        st_spill_pin_scratch_.push_back(clear_bg);
    }
    compute_pipeline_bound_ = 0;
    compute_groups_.clear();
    compute_pass_valid_ = false;
    note_recorded_resources(st_spill_pin_scratch_);

    ++stats_.st_spill_dispatches;
    stats_.st_spill_zero_entries += st_spill_plan_scratch_.zero_entries;
    stats_.st_spill_pool_wraps += wrapped ? 1u : 0u;
    pending_st_spill_slice_ = slice;
    pending_st_spill_active_ = true;
    *out_slice = slice;
    return true;
}

void CommandListBridge::flush_st_spill() {
    if (!pending_st_spill_active_) {
        return;
    }
    pending_st_spill_active_ = false;
    if (!pending_st_spill_slice_.valid() || st_spill_plan_scratch_.scatters.empty()) {
        return;
    }
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t slice_word_base = static_cast<uint32_t>(pending_st_spill_slice_.byte_offset / 4ull);
    st_spill_pin_scratch_.clear();
    st_spill_pin_scratch_.push_back(pending_st_spill_slice_.buffer_id);
    st_spill_pin_scratch_.push_back(params_ring);

    for (const st_spill::ScatterOp& op : st_spill_plan_scratch_.scatters) {
        const bool use_intermediate = op.needs_render_out || op.depth_twin;
        const uint32_t scatter_dst = use_intermediate ? op.intermediate_texture_id : op.texture_id;
        StorageRedirect redirect{};
        if (use_intermediate) {
            redirect.texture = op.texture_id;
            redirect.intermediate = op.intermediate_texture_id;
            redirect.format = op.target_format;
            redirect.storage_format = op.scatter_format;
            redirect.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
            redirect.access = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
            redirect.mip = op.mip;
            redirect.base_layer = op.base_layer;
            redirect.layer_count = 1u;
            redirect.extent[0] = op.width;
            redirect.extent[1] = op.height;
            redirect.extent[2] = 1u;
            redirect.depth_twin = op.depth_twin;
            redirect.stencil_twin = op.stencil_twin;
            redirect.depth_format = op.depth_twin ? op.target_format : 0u;
            redirect.depth_encoding =
                depth_twin_encoding_from_flags(redirect.depth_format, redirect.storage_format, op.depth_unorm16);
            redirect.render_copy_out = op.needs_render_out && !op.depth_twin;
            device_.note_intermediates_used(std::span<const uint32_t>(&op.intermediate_texture_id, 1u));
            // Preserve 100% of unwritten texels across sparse dispatches before scattering dirty
            // texels into the twin / storage intermediate and copying back to the target texture.
            if (op.depth_twin) {
                if (op.stencil_twin) {
                    emit_stencil_twin_in(redirect);
                } else {
                    emit_depth_twin_in(redirect);
                }
            } else {
                emit_storage_conversion(redirect, /*into_intermediate=*/true);
            }
        }

        const StateBridgeDevice::StSpillPipeline scatter_pass =
            device_.st_spill_scatter_pipeline(op.scatter_format, op.view_dimension, encoder_);
        const uint32_t params_off = allocate_ring(sizeof(st_spill::ScatterPassParams));
        const uint32_t scatter_bg = device_.st_spill_scatter_group(
            scatter_pass, params_ring, pending_st_spill_slice_.buffer_id, scatter_dst, op.scatter_format,
            op.view_dimension, op.mip, op.base_layer, encoder_);
        st_spill::emit_scatter_dispatch(encoder_, scatter_pass.pipeline, scatter_bg, params_ring, params_off,
                                        slice_word_base, op);
        st_spill_pin_scratch_.push_back(op.texture_id);
        if (op.intermediate_texture_id != 0) {
            st_spill_pin_scratch_.push_back(op.intermediate_texture_id);
        }
        st_spill_pin_scratch_.push_back(scatter_bg);
        ++stats_.st_spill_scatters;

        if (op.depth_twin) {
            if (op.stencil_twin) {
                stencil_twin_.note_twin_written(redirect.texture, redirect.mip, redirect.base_layer);
                stencil_twin_flush_[redirect.texture] = redirect;
                emit_stencil_twin_out(redirect);
            } else {
                depth_twin_.note_twin_written(redirect.texture, redirect.mip, redirect.base_layer);
                depth_twin_flush_[redirect.texture] = redirect;
                emit_depth_twin_out(redirect);
            }
            ++stats_.st_spill_render_outs;
        } else if (op.needs_render_out) {
            emit_storage_render_out(redirect);
            ++stats_.st_spill_render_outs;
        }

        const WrittenTexture w{op.texture_id, op.mip};
        if (dispatch_written_.size() < 64 &&
            std::find(dispatch_written_.begin(), dispatch_written_.end(), w) == dispatch_written_.end()) {
            dispatch_written_.push_back(w);
        }
    }

    note_recorded_resources(st_spill_pin_scratch_);
    compute_pipeline_bound_ = 0;
    compute_groups_.clear();
    compute_pass_valid_ = false;
}

bool CommandListBridge::prepare_render_draw() {
    sync_uav_dummy_target();
    ro_pack::Slice ro_pack_slice{};
    ro_pack_direct::Bindings ro_direct{};
    uint32_t ro_pack_bg = 0;
    const bool has_layout_g3 = graphics_pso_ != nullptr && graphics_pso_->layout_ != nullptr &&
                               graphics_pso_->layout_->groups.size() > ro_pack::kBindGroup;
    const bool has_ro_pack = has_layout_g3 && graphics_pso_->layout_->ro_pack;
    const bool has_mesh_output = has_layout_g3 && graphics_pso_->layout_->mesh_base != nullptr;
    const size_t prev_pass_begin = (has_ro_pack && render_pass_open_) ? render_pass_begin_at_ : kNoPacket;
    const size_t segs_before = ro_pack_segments_.segs.size();
    std::optional<barrier_filter::ActivePassResources> saved_pass_resources;
    if (prev_pass_begin != kNoPacket) {
        saved_pass_resources.emplace(pass_resources_);
    }
    if (has_ro_pack) {
        if (!prepare_ro_pack(d3d::BindPoint::Graphics, graphics_pso_->layout_, graphics_pso_->ro_pack_plan_.get(),
                             /*end_open_render_pass=*/true, &ro_pack_slice, &ro_direct)) {
            ++stats_.draws_skipped;
            diagnostics_ |= BridgeDiag::DrawSkipped;
            return false;
        }
    } else if (has_mesh_output) {
        device_.ensure_layout_emitted(graphics_pso_->layout_, encoder_);
    }
    if (has_ro_pack || has_mesh_output) {
        ro_pack_bg = device_.runtime_group3_bind_group(
            *graphics_pso_->layout_->groups[ro_pack::kBindGroup], has_ro_pack ? &ro_pack_slice : nullptr, nullptr,
            encoder_, nullptr, has_mesh_output, has_ro_pack ? &ro_direct : nullptr, &group3_mru_);
        if (ro_pack_bg == 0) {
            ++stats_.draws_skipped;
            diagnostics_ |= BridgeDiag::DrawSkipped;
            return false;
        }
        note_recorded_resource(ro_pack_bg);
    }

    const bool has_split_seg = prev_pass_begin != kNoPacket && ro_pack_segments_.segs.size() == segs_before + 1u;
    bool ok = false;
    // Attempt 1 may find fragment storage bindings redirected to intermediates that the pass has not
    // copied in yet: the pass ends, the conversions run, and attempt 2 reopens it (loadOp load).
    for (int attempt = 0; attempt < 2; ++attempt) {
        ok = tracker_.prepare_draw(&device_.pipeline_cache());
        drain_events();
        if (attempt == 0 && ok && has_split_seg && render_pass_open_ && render_pass_begin_at_ != kNoPacket) {
            constexpr size_t kBeginSize = sizeof(GpuPacketHeader) + sizeof(GpuBeginRenderPassPayload);
            const auto& seg = ro_pack_segments_.segs[segs_before];
            if (ro_pack_segments_.attach_render_pass_split(
                    segs_before, encoder_.data(), encoder_.size(), prev_pass_begin, seg.split_end_begin,
                    seg.split_end_end, render_pass_begin_at_, render_pass_begin_at_ + kBeginSize)) {
                pass_resources_ = std::move(*saved_pass_resources);
            }
        }
        if (ok && graphics_pso_ != nullptr && graphics_pso_->layout_ != nullptr && graphics_pso_->layout_->dyn_heap) {
            pass_resources_.note_dyn_heap();
        }
        slot_trace_draw_ = attempt == 0 && ok && slot_trace_wanted();
        if (ok && graphics_pso_ != nullptr && graphics_pso_->layout_ != nullptr &&
            graphics_pso_->plans_ != nullptr && graphics_pso_->plans_->size() == graphics_pso_->layout_->groups.size() &&
            !apply_bind_groups(d3d::BindPoint::Graphics, graphics_pso_->layout_, graphics_pso_->plans_,
                               &render_groups_, true)) {
            ++stats_.draws_skipped;
            diagnostics_ |= BridgeDiag::DrawSkipped;
            return false;
        }
        if (ok && ro_pack_bg != 0) {
            if (render_groups_.size() <= ro_pack::kBindGroup) {
                render_groups_.resize(ro_pack::kBindGroup + 1u);
            }
            if (render_groups_[ro_pack::kBindGroup].bind_group_id != ro_pack_bg) {
                const GpuSetBindGroup2Payload set{ro_pack::kBindGroup, ro_pack_bg, 0u, 0u};
                encoder_.emit_pod(GpuOpcode::SetBindGroup2, set);
                render_groups_[ro_pack::kBindGroup].bind_group_id = ro_pack_bg;
                render_groups_[ro_pack::kBindGroup].clear_offsets();
                render_groups_[ro_pack::kBindGroup].member = 0;
            }
        }
        if (!ok) {
            break;
        }
        std::vector<storage_home_reloc::HomeEntry> active_homes;
        const bool need_home_in = collect_graphics_homes_needing_in(&active_homes);
        std::vector<StorageRedirect> active;
        bool need_redirect_in = false;
        if (!redirects_.empty()) {
            for (const BoundGroup& b : render_groups_) {
                if (const auto it = redirects_.find(b.bind_group_id); it != redirects_.end()) {
                    active.insert(active.end(), it->second.begin(), it->second.end());
                }
            }
            note_redirects_used(active);
            // The same texture as a render attachment of this pass: detected and counted, not converted.
            active.erase(std::remove_if(active.begin(), active.end(),
                                        [&](const StorageRedirect& r) {
                                            const bool alias = std::find(om_attachments_.begin(), om_attachments_.end(),
                                                                         r.texture) != om_attachments_.end();
                                            stats_.storage_views_attachment_alias += alias ? 1u : 0u;
                                            return alias;
                                        }),
                         active.end());
            const auto tracked = [&](const StorageRedirect& r) {
                return std::any_of(pass_redirects_.begin(), pass_redirects_.end(),
                                   [&](const StorageRedirect& o) { return o.same_target(r); });
            };
            for (const StorageRedirect& r : active) {
                need_redirect_in |= !tracked(r);
            }
        }
        if ((!need_redirect_in && !need_home_in) || attempt == 1) {
            for (const StorageRedirect& r : active) {
                const bool tracked = std::any_of(pass_redirects_.begin(), pass_redirects_.end(),
                                                 [&](const StorageRedirect& o) { return o.same_target(r); });
                if (!tracked) {
                    pass_redirects_.push_back(r);
                }
            }
            for (const storage_home_reloc::HomeEntry& h : active_homes) {
                pass_home_tracker_.note_copied_in(h, h.writable);
            }
            break;
        }
        tracker_.flush_pending_clears();
        tracker_.end_render_pass();
        drain_events();  // converts out what the pass wrote so far (redirects + home writebacks)
        for (const StorageRedirect& r : active) {
            emit_storage_conversion(r, true);  // real texture -> intermediate (preserves unwritten texels)
        }
        if (!active_homes.empty()) {
            emit_home_copies_list(active_homes, /*in=*/true, /*record_writeback=*/false);
            for (const storage_home_reloc::HomeEntry& h : active_homes) {
                pass_home_tracker_.note_copied_in(h, h.writable);
            }
        }
        compute_pipeline_bound_ = 0;
        compute_groups_.clear();
        compute_pass_valid_ = false;
        pass_redirects_ = std::move(active);
    }
    if (!ok) {
        ++stats_.draws_skipped;
        diagnostics_ |= BridgeDiag::DrawSkipped;
    }
    return ok;
}

void CommandListBridge::apply_input_assembler(bool indexed) {
    uint32_t ia_ids[pso::kMaxVertexBuffers + 1] = {};
    size_t ia_id_count = 0;

    const uint32_t default_mask =
        graphics_pso_ != nullptr ? graphics_pso_->pso().translation().default_vertex_slot_mask : 0u;
    if (default_mask != 0) [[unlikely]] {
        const uint32_t def_id = device_.ensure_default_vertex_buffer(encoder_);
        uint32_t rem = default_mask & ((1u << pso::kMaxVertexBuffers) - 1u);
        while (rem != 0) {
            const uint32_t slot = static_cast<uint32_t>(std::countr_zero(rem));
            rem &= rem - 1u;
            if (pass_vertex_buffers_[slot].buffer_id != def_id || pass_vertex_buffers_[slot].offset != 0) {
                encoder_.set_vertex_buffer(slot, def_id, 0);
                pass_vertex_buffers_[slot] = VertexBinding{def_id, 0};
            }
        }
    }

    uint32_t rem_vb = active_vertex_slots_;
    while (rem_vb != 0) {
        const uint32_t slot = static_cast<uint32_t>(std::countr_zero(rem_vb));
        rem_vb &= rem_vb - 1u;
        const VertexBinding& vb = vertex_buffers_[slot];
        ia_ids[ia_id_count++] = vb.buffer_id;
        if ((default_mask & (1u << slot)) == 0 &&
            (pass_vertex_buffers_[slot].buffer_id != vb.buffer_id || pass_vertex_buffers_[slot].offset != vb.offset)) {
            encoder_.set_vertex_buffer(slot, vb.buffer_id, vb.offset);
            pass_vertex_buffers_[slot] = vb;
        }
    }

    if (indexed && index_buffer_.buffer_id != 0) {
        ia_ids[ia_id_count++] = index_buffer_.buffer_id;
        if (pass_index_buffer_.buffer_id != index_buffer_.buffer_id ||
            pass_index_buffer_.format != index_buffer_.format ||
            pass_index_buffer_.offset != index_buffer_.offset) {
            encoder_.set_index_buffer(index_buffer_.buffer_id, index_buffer_.format, index_buffer_.offset);
            pass_index_buffer_ = index_buffer_;
        }
    }

    if (ia_id_count != 0) {
        const std::span<const uint32_t> ia_span(ia_ids, ia_id_count);
        if (!cl_hot_.check_and_mark_ia(ia_span, device_.frame_flush_epoch())) {
            note_recorded_resources(ia_span);
        }
        for (size_t i = 0; i < ia_id_count; ++i) {
            pass_resources_.add_bound_ro_buffer(ia_ids[i]);
        }
    }
}

namespace {
constexpr uint32_t kD3DTopologyRectList = 17u;
constexpr uint32_t kMaxRectListStartRects = 0x2AAAAAAAu;  // 715827882 * 6 == 0xFFFFFFFCu (no u32 overflow)

uint32_t expand_rect_list_vertex_count(uint32_t vertices) noexcept {
    return std::min<uint32_t>(vertices / 3u, kMaxRectListStartRects) * 6u;
}

// Xbox DI_PT_RECTLIST (topology 17) has no WebGPU equivalent: temporarily switches the state
// tracker to TriangleList during pipeline preparation and restores the guest topology on exit.
struct RectListTopologyGuard {
    pso::CommandListStateTracker& tracker;
    pso::D3DPrimitiveTopology saved = pso::D3DPrimitiveTopology::Undefined;
    bool active = false;
    ~RectListTopologyGuard() {
        if (active) {
            tracker.IASetPrimitiveTopology(saved);
        }
    }
};
}  // namespace

bool CommandListBridge::is_rect_list_expanded_draw() const noexcept {
    return graphics_pso_ != nullptr && graphics_pso_->rect_list_expanded_ &&
           static_cast<uint32_t>(tracker_.variant_state().topology) == kD3DTopologyRectList;
}

void CommandListBridge::DrawInstanced(uint32_t vertex_count_per_instance,
                                      uint32_t instance_count,
                                      uint32_t start_vertex_location,
                                      uint32_t start_instance_location) {
    if (!writable()) {
        return;
    }
    const bool expand_rect_list = is_rect_list_expanded_draw();
    RectListTopologyGuard rect_list_guard{tracker_};
    if (expand_rect_list) {
        rect_list_guard.saved = tracker_.variant_state().topology;
        rect_list_guard.active = true;
        tracker_.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    }
    if (!prepare_render_draw()) {
        return;
    }
    apply_input_assembler(false);
    const uint32_t draw_verts =
        expand_rect_list ? expand_rect_list_vertex_count(vertex_count_per_instance) : vertex_count_per_instance;
    const uint32_t draw_start =
        expand_rect_list ? expand_rect_list_vertex_count(start_vertex_location) : start_vertex_location;
    encoder_.draw(draw_verts, instance_count, draw_start, start_instance_location);
    ++stats_.draws;
}

void CommandListBridge::DrawIndexedInstanced(uint32_t index_count_per_instance,
                                             uint32_t instance_count,
                                             uint32_t start_index_location,
                                             int32_t base_vertex_location,
                                             uint32_t start_instance_location) {
    if (!writable()) {
        return;
    }
    if (index_buffer_.buffer_id == 0) {
        ++stats_.draws_skipped;
        diagnostics_ |= BridgeDiag::DrawSkipped;
        return;
    }
    if (!prepare_render_draw()) {
        return;
    }
    apply_input_assembler(true);
    encoder_.draw_indexed(index_count_per_instance, instance_count, start_index_location, base_vertex_location,
                          start_instance_location);
    ++stats_.draws;
}

ComputePipelineState* CommandListBridge::prepare_compute_dispatch() {
    return prepare_compute_dispatch(compute_pso_, d3d::BindPoint::Compute);
}

ComputePipelineState* CommandListBridge::prepare_compute_dispatch(ComputePipelineState* state,
                                                                  d3d::BindPoint bind_point) {
    // G7: pending clears must land and the render pass must end before compute work.
    tracker_.flush_pending_clears();
    tracker_.end_render_pass();
    drain_events();
    if (state == nullptr || state->pipeline_id_ == 0) {
        diagnostics_ |= BridgeDiag::NoComputePipeline;
        return nullptr;
    }
    // Lock-free fast-path (#2419): skip device-global mutexes after first claim for this recovery gen.
    const uint32_t rec_gen = eager_pso::recovery_generation();
    if (!state->eager_.is_compute_claimed(rec_gen)) {
        // A pipeline the prewarm built (with another layout than this state's: created again) or a new one.
        bool create = device_.claim_compute_creation(state->pipeline_id_) ||
                      device_.note_pipeline_reached(state->pipeline_id_, state->layout_);
        const bool eager_rerequest = !create && state->eager_.claim_rerequest(state->pipeline_id_);
        if (state->eager_.first_use()) {
            eager_pso::note_compute_first_use(!create);
        }
        if (eager_rerequest) {  // sent eagerly before a device recovery, not dispatched yet: send it again
            create = true;
            eager_pso::note_rerequested();
        }
        if (create) {
            GpuCreateComputePipeline2Payload payload{};
            payload.id = state->pipeline_id_;
            payload.cs_module_id = state->cs_module_id_;
            if (state->layout_ != nullptr) {
                device_.ensure_layout_emitted(state->layout_, encoder_);
                payload.pipeline_layout_id = state->layout_->id;
            }
            std::memcpy(&payload.key, &state->key_, sizeof(payload.key));
            device_.emit_device_object(payload.id, encoder_, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateComputePipeline2, &payload, sizeof(payload));
            });
            ++stats_.pipelines_created;
            diagnostics_ |= state->diagnostics_;
            device_.record_compute_pipeline(state->key_, state->cs_module_id_, state->layout_);
        }
        state->eager_.mark_compute_claimed(rec_gen);
    }
    // Phase 1 ro_pack + Phase 2 st_spill: prepare BEFORE setting the consumer's compute pipeline
    // and bind groups so internal copy / dirty-clear compute passes never overwrite the consumer's
    // pipeline or group-0 bindings.
    pending_st_spill_active_ = false;
    pending_st_spill_slice_ = {};
    ro_pack::Slice ro_pack_slice{};
    ro_pack_direct::Bindings ro_direct{};
    bool has_ro_pack_slice = false;
    st_spill::Slice st_spill_slice{};
    bool has_st_spill_slice = false;
    const bool has_mesh_output = state->layout_ != nullptr && state->layout_->mesh_base != nullptr &&
                                 state->layout_->groups.size() > kMeshOutputGroup;
    const bool rt_active_and_disabled = state->layout_ != nullptr && state->layout_->rt_arena &&
                                        !device_.options().rt_enabled;
    if (!rt_active_and_disabled && state->layout_ != nullptr && state->layout_->ro_pack &&
        state->layout_->groups.size() > ro_pack::kBindGroup) {
        if (!prepare_ro_pack(bind_point, state->layout_, state->ro_pack_plan_.get(),
                             /*end_open_render_pass=*/false, &ro_pack_slice, &ro_direct)) {
            return nullptr;
        }
        has_ro_pack_slice = true;
    }
    active_compute_shader_ = state->key_.cs_shader;
    if (!rt_active_and_disabled && state->layout_ != nullptr && state->layout_->st_spill &&
        state->layout_->groups.size() > st_spill::kBindGroup) {
        if (!prepare_st_spill(bind_point, state->layout_, state->st_spill_plan_.get(), &st_spill_slice,
                              state->key_.cs_shader)) {
            return nullptr;
        }
        has_st_spill_slice = true;
    }
    dyn_heap::Bindings dyn_bindings{};
    const bool has_dyn_heap = state->layout_ != nullptr && state->layout_->dyn_heap &&
                              state->layout_->groups.size() > dyn_heap::kBindGroup;
    if (has_dyn_heap && !prepare_dyn_heap(&dyn_bindings)) {
        pending_st_spill_active_ = false; pending_st_spill_slice_ = {};
        return nullptr;
    }
    if (has_dyn_heap) { const uint8_t ex = state->layout_->dyn_heap_extra_arenas; if (ex < 1u) { dyn_bindings.arena1 = 0u; dyn_bindings.arena1_bytes = 0u; } if (ex < 2u) { dyn_bindings.arena2 = 0u; dyn_bindings.arena2_bytes = 0u; } if (ex < 3u) { dyn_bindings.arena3 = 0u; dyn_bindings.arena3_bytes = 0u; } }
    if (!compute_pass_valid_ || compute_pipeline_bound_ != state->pipeline_id_) {
        note_recorded_resource(state->pipeline_id_);
        encoder_.set_compute_pipeline(state->pipeline_id_);
        // #2419: a new pipeline in the same pass keeps the pass's bind groups (WebGPU semantics): a
        // group of another layout is another bind group id and is set again by apply_bind_groups.
        if (!compute_pass_valid_) {
            compute_groups_.clear();
        }
        compute_pass_valid_ = true;
        compute_pipeline_bound_ = state->pipeline_id_;
    }
    if (state->layout_ != nullptr && state->plans_ != nullptr &&
        state->plans_->size() == state->layout_->groups.size() &&
        !apply_bind_groups(bind_point, state->layout_, state->plans_, &compute_groups_, false)) {
        pending_st_spill_active_ = false; pending_st_spill_slice_ = {};
        return nullptr;
    }
    if (state->layout_ != nullptr && state->layout_->rt_arena) {
        if (!prepare_rt_dispatch(state, has_ro_pack_slice ? &ro_pack_slice : nullptr,
                                 has_st_spill_slice ? &st_spill_slice : nullptr, has_mesh_output, bind_point,
                                 has_dyn_heap ? &dyn_bindings : nullptr, has_ro_pack_slice ? &ro_direct : nullptr)) {
            pending_st_spill_active_ = false; pending_st_spill_slice_ = {};
            return nullptr;
        }
    } else if (has_ro_pack_slice || has_st_spill_slice || has_dyn_heap || has_mesh_output) {
        const uint32_t group = device_.runtime_group3_bind_group(
            *state->layout_->groups[ro_pack::kBindGroup], has_ro_pack_slice ? &ro_pack_slice : nullptr,
            has_st_spill_slice ? &st_spill_slice : nullptr, encoder_, has_dyn_heap ? &dyn_bindings : nullptr,
            has_mesh_output, has_ro_pack_slice ? &ro_direct : nullptr, &group3_mru_);
        if (group == 0) {
            pending_st_spill_active_ = false; pending_st_spill_slice_ = {};
            return nullptr;
        }
        note_recorded_resource(group);
        if (compute_groups_.size() <= ro_pack::kBindGroup) {
            compute_groups_.resize(ro_pack::kBindGroup + 1u);
        }
        BoundGroup& g3 = compute_groups_[ro_pack::kBindGroup];
        if (g3.bind_group_id != group || g3.offsets_size() != 0) {
            const GpuSetBindGroup2Payload set{ro_pack::kBindGroup, group, 0u, 0u};
            encoder_.emit_pod(GpuOpcode::SetBindGroup2, set);
            g3.bind_group_id = group;
            g3.clear_offsets();
            g3.member = 0;
        }
    }
    return state;
}

bool CommandListBridge::prepare_rt_dispatch(ComputePipelineState* state, const ro_pack::Slice* ro_pack_slice,
                                            const st_spill::Slice* st_spill_slice, bool include_mesh_output,
                                            d3d::BindPoint bind_point, const dyn_heap::Bindings* dyn,
                                            const ro_pack_direct::Bindings* ro_direct) {
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.swap(rt_ranges_);
    const std::vector<rt_residency::AddressSource>& sources = state->layout_->rt_address_sources;
    rt_residency::DispatchInputs in;
    if (!sources.empty()) {
        populate_rt_dispatch_inputs(root_args_, bind_point, device_, &in);
    }
    const uint32_t group =
        device_.rt_prepare_dispatch(*state->layout_->groups[rt_arena::kBindGroup], ranges, encoder_,
                                    sources.empty() ? nullptr : &sources, sources.empty() ? nullptr : &in,
                                    ro_pack_slice, st_spill_slice, include_mesh_output, dyn, ro_direct);
    if (group == 0) {
        ++stats_.rt_skipped;
        return false;
    }
    note_recorded_resource(group);
    if (compute_groups_.size() <= rt_arena::kBindGroup) {
        compute_groups_.resize(rt_arena::kBindGroup + 1u);
    }
    BoundGroup& g3 = compute_groups_[rt_arena::kBindGroup];
    if (!compute_pass_valid_ || g3.bind_group_id != group || g3.offsets_size() != 0) {
        const GpuSetBindGroup2Payload set{rt_arena::kBindGroup, group, 0u, 0u};
        encoder_.emit_pod(GpuOpcode::SetBindGroup2, set);
        g3.bind_group_id = group;
        g3.clear_offsets();
        g3.member = 0;
    }
    ++stats_.rt_dispatches;
    return true;
}

void CommandListBridge::RtRequireRange(uint64_t addr, uint64_t size) {
    rt_ranges_.emplace_back(addr, size);
}

// prepare_mesh_stage, prepare_mesh_draw, mesh_compute_prologue/epilogue, and DispatchMesh
// live in runtime/gpu/state_bridge_mesh_indirect.cpp.

void CommandListBridge::trace_indirect_sample(const IndirectExecution& e) {
    writer_trace::Trace& trace = writer_trace::global();
    if (device_.options().present_count) {
        trace.set_present_count(device_.options().present_count);
    }
    trace.poll();
    // Type 105 is a dispatch record run with a compute PSO bound; mesh commands are type 10.
    const uint32_t type = e.kind == IndirectKind::DispatchMesh ? 10u
                          : e.kind == IndirectKind::Dispatch   ? 105u
                          : e.kind == IndirectKind::DrawIndexed ? 1u
                                                                : 0u;
    const uint64_t args_offset = e.args_offset + uint64_t{e.work_word} * 4u;
    const uint64_t base = device_.buffer_gpu_va(e.args_buffer);
    const uint64_t shader = e.kind == IndirectKind::Dispatch && compute_pso_ != nullptr ? compute_pso_->key_.cs_shader : 0;
    writer_trace::Sample* s = trace.begin_sample(type, e.args_buffer, args_offset, base != 0 ? base + args_offset : 0, shader);
    if (s == nullptr) {
        return;
    }
    GpuReadbackBufferPayload rb{};
    rb.seq = 1;
    rb.buffer_id = e.args_buffer;
    rb.src_offset = args_offset;
    rb.size = 12;
    rb.dst_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s->words));
    rb.done_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&s->done[0]));
    Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), e.args_buffer);
}

bool CommandListBridge::drop_null_storage_dispatch(uint32_t pipeline_id) {
    if (!device_.options().drop_null_storage_dispatch) {
        return false;
    }
    bool null_write = false;
    for (const BoundGroup& b : compute_groups_) {
        null_write = null_write || b.null_write_entries != 0;
    }
    if (!null_write) {
        return false;
    }
    ++stats_.dispatches_dropped_null_storage;
    diagnostics_ |= BridgeDiag::NullStorageDispatchDropped;
    if (null_storage_pipelines_.insert(pipeline_id).second) {
        ++stats_.null_storage_dispatch_pipelines;
    }
    return true;
}

// Compute redirect/rebind helpers live in runtime/gpu/state_bridge_mesh_indirect.h.

void CommandListBridge::trace_compute_writes(const ComputePipelineState* state, bool indirect, bool emitted) {
    if (emitted && dyn_heap::enabled()) {
        note_dyn_heap_writes();
    }
    writer_trace::Trace& trace = writer_trace::global();
    if (!trace.enabled() || state == nullptr) {
        return;
    }
    for (const BoundGroup& b : compute_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.written_buffers) {
            writer_trace::Write rec;
            rec.resource_id = w.id;
            rec.offset = w.offset;
            rec.bytes = w.bytes;
            const uint64_t base = device_.buffer_gpu_va(w.id);
            rec.va = base != 0 ? base + w.offset : 0;
            rec.shader = state->key_.cs_shader;
            rec.kind = indirect ? writer_trace::WriteKind::DispatchIndirect : writer_trace::WriteKind::Dispatch;
            rec.emitted = emitted;
            trace.note_write(rec);
            writer_trace::WriterSample* ws =
                emitted ? trace.begin_writer_sample(w.id, w.offset, w.bytes, rec.shader, indirect) : nullptr;
            if (ws != nullptr) {
                GpuReadbackBufferPayload rb{};
                rb.seq = 1;
                rb.buffer_id = w.id;
                rb.src_offset = w.offset;
                rb.size = ws->bytes;
                rb.dst_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ws->before));
                rb.done_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ws->done_before[0]));
                Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), w.id);
                pending_writer_samples_.push_back(ws);
            }
        }
    }
    if (!pending_writer_samples_.empty()) {  // the read-back may split the pass: set the stage again
        rebind_compute_pipeline_and_groups(encoder_, state->pipeline_id_, compute_groups_);
    }
}

void CommandListBridge::trace_writer_after() {
    for (writer_trace::WriterSample* ws : pending_writer_samples_) {
        GpuReadbackBufferPayload rb{};
        rb.seq = 1;
        rb.buffer_id = ws->resource_id;
        rb.src_offset = ws->offset;
        rb.size = ws->bytes;
        rb.dst_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ws->after));
        rb.done_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ws->done_after[0]));
        Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), ws->resource_id);
    }
    pending_writer_samples_.clear();
}

void CommandListBridge::Dispatch(uint32_t thread_group_count_x,
                                 uint32_t thread_group_count_y,
                                 uint32_t thread_group_count_z) {
    if (!writable() || thread_group_count_x == 0 || thread_group_count_y == 0 || thread_group_count_z == 0) {
        pending_st_spill_active_ = false; pending_st_spill_slice_ = {}; return;
    }
    dispatch_clamp_batch_.close();
    ComputePipelineState* state = prepare_compute_dispatch();
    if (state == nullptr) {
        return;
    }
    if (drop_null_storage_dispatch(state->pipeline_id_)) {
        pending_st_spill_active_ = false; pending_st_spill_slice_ = {};
        trace_compute_writes(state, false, false);
        return;
    }
    trace_compute_writes(state, false, true);
    // #482: storage bindings redirected to an intermediate texture. Dispatches in one compute pass
    // are separate usage scopes, so the conversions run as dispatches around the stage's.
    std::vector<StorageRedirect> active;
    collect_active_compute_redirects(compute_groups_, redirects_, &active);
    note_redirects_used(active);
    bool copied_in = emit_compute_redirects_in(
        active,
        /*copy_in_write_only=*/true,
        [this](const StorageRedirect& r) { return emit_stencil_twin_in(r); },
        [this](const StorageRedirect& r) { return emit_depth_twin_in(r); },
        [this](const StorageRedirect& r) { emit_storage_conversion(r, true); });
    copied_in = emit_home_copies(true) || copied_in;
    if (copied_in) {  // the stage's pipeline and bind groups again
        rebind_compute_stage(state, d3d::BindPoint::Compute);
    }
    encoder_.dispatch_compute(thread_group_count_x, thread_group_count_y, thread_group_count_z);
    ++stats_.dispatches;
    const bool homes_out = emit_home_copies(false);
    if (!pending_writer_samples_.empty()) {
        trace_writer_after();
    }
    record_compute_written_textures(compute_groups_, &dispatch_written_);
    flush_st_spill();
    if (state->layout_ != nullptr && state->layout_->rt_arena) {
        GpuReadbackBufferPayload rb{};
        uint32_t stats_buffer = 0;
        if (device_.rt_fault_readback_begin(&rb, &stats_buffer)) {
            Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), stats_buffer, kGpuPacketFlagNonBlockingReadback);
        }
    }
    emit_compute_redirects_out(
        active,
        [this](const StorageRedirect& r) {
            for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
                stencil_twin_.note_twin_written(r.texture, r.mip, layer);
            }
            stencil_twin_flush_[r.texture] = r;
            emit_stencil_twin_out(r);  // the twin -> the stencil plane (clear + eight masked draws)
        },
        [this](const StorageRedirect& r) {
            for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
                depth_twin_.note_twin_written(r.texture, r.mip, layer);
            }
            depth_twin_flush_[r.texture] = r;
            emit_depth_twin_out(r);  // the twin -> the depth plane (a draw writing frag_depth)
        },
        [this](const StorageRedirect& r) {
            emit_storage_conversion(r, false);  // what the stage wrote: intermediate -> real texture
        });
    if (!active.empty() || homes_out) {  // the next dispatch sets the stage's pipeline and bind groups again
        compute_pipeline_bound_ = 0;
        compute_groups_.clear();
    }
}

namespace {
// One clamp pass: params upload, pipeline, bind group, dispatch. The encoded size does not depend
// on the values, so a run's slots can be reserved ahead of time and patched. When `emit_params_write`
// is false (dedup hit in the same ring lap), inline passes omit the WriteBuffer completely while
// patched batch slots (`pad_if_elided`) substitute a same-size Nop to preserve kIndirectClampSlotBytes.
inline constexpr size_t kClampParamsWritePacketBytes =
    sizeof(GpuPacketHeader) + sizeof(GpuWriteBufferPayload) + 32u;

void encode_clamp_pass(CommandEncoder& enc, uint32_t pipeline, uint32_t params_ring, uint32_t params_offset,
                       const uint32_t (&params)[8], uint32_t group, uint32_t window, uint32_t count,
                       bool emit_params_write = true, bool pad_if_elided = false) {
    if (emit_params_write) {
        enc.write_buffer(params_ring, params_offset, params, sizeof(params));
    } else if (pad_if_elided) {
        enc.nop_padded(static_cast<uint32_t>(kClampParamsWritePacketBytes - sizeof(GpuPacketHeader)));
    }
    enc.set_compute_pipeline(pipeline);
    const GpuSetBindGroup2Payload set{0u, group, 2u, 0u};
    const uint32_t offsets[2] = {params_offset, window};
    enc.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set), offsets, sizeof(offsets));
    enc.dispatch_compute((count + 63u) / 64u, 1, 1);
}
}  // namespace

bool CommandListBridge::emit_indirect_clamp(const IndirectExecution& e, uint32_t count, uint32_t* ring,
                                            uint32_t* out_offset, bool rect_list_expand, uint32_t split_slots) {
    // Backlog 41: clamps of plain draws are batched. R6 #5a (#2419): consecutive DispatchIndirect
    // clamps without intervening UAV writes to their argument/count buffers are batched into
    // same-pipeline patchable slots (omitting redundant SetComputePipeline and pass churn).
    const bool batchable = e.kind == IndirectKind::Draw || e.kind == IndirectKind::DrawIndexed;
    const bool dispatch_batchable = e.kind == IndirectKind::Dispatch && e.constant_count == 0 && split_slots == 0;
    if (batchable) {
        dispatch_clamp_batch_.close();
        clamp_batch_.scan(encoder_.data(), encoder_.size());
    } else if (dispatch_batchable) {
        clamp_batch_.close();
        dispatch_clamp_batch_.scan(encoder_.data(), encoder_.size());
    } else {
        clamp_batch_.close();
        dispatch_clamp_batch_.close();
    }
    const bool split_readback_ready =
        e.kind == IndirectKind::Dispatch && indirect_split::readback().poll_and_ready();
    const bool candidate =
        batchable && clamp_batch_.open() && device_.indirect_clamp_group_known(e.args_buffer, e.count_buffer);
    const bool dispatch_candidate = dispatch_batchable && !split_readback_ready && dispatch_clamp_batch_.open() &&
                                    device_.indirect_clamp_group_known(e.args_buffer, e.count_buffer);
    const auto end_pass = [&] {
        // The clamp pass is compute work: the render pass ends first.
        tracker_.flush_pending_clears();
        tracker_.end_render_pass();
        drain_events();
    };
    if (!candidate && !dispatch_candidate) {
        end_pass();
    }
    const size_t size_before = encoder_.size();
    const uint32_t clamp_kind = (e.kind == IndirectKind::Draw && rect_list_expand)
                                    ? kIndirectClampKindDrawRectListExpanded
                                : (e.kind == IndirectKind::DrawIndexed && e.rect_list_indexed_expand)
                                    ? kIndirectClampKindDrawIndexedRectListExpanded
                                : split_slots != 0 ? indirect_split::kClampKind
                                                   : static_cast<uint32_t>(e.kind);
    const StateBridgeDevice::IndirectClamp clamp = device_.indirect_clamp(encoder_, clamp_kind);
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    uint32_t index_limit = 0xFFFFFFFFu;
    uint32_t group_limit = kMaxIndirectWorkgroups;
    if (e.kind == IndirectKind::DrawIndexed && index_buffer_.size_in_bytes != 0) {
        index_limit = index_buffer_.size_in_bytes / (index_buffer_.format == GpuIndexFormat::Uint32 ? 4u : 2u);
    } else if (e.kind == IndirectKind::DispatchMesh && mesh_pso_ != nullptr) {
        index_limit = mesh_pso_->output_.max_primitives * 3u;  // draw vertices per group
        group_limit = mesh_max_groups(mesh_pso_->output_);
    } else if (e.kind == IndirectKind::Dispatch) {
        index_limit = indirect_split::pack_dispatch_index_limit(
            compute_pso_ != nullptr ? compute_pso_->key_.cs_shader : 0ull, split_slots);
    }
    const uint32_t params[8] = {static_cast<uint32_t>(e.args_offset / 4u) + e.work_word,
                                e.stride / 4u,
                                count,
                                static_cast<uint32_t>(e.count_offset / 4u),
                                e.count_buffer != 0 ? 1u : 0u,
                                clamp_kind,
                                index_limit,
                                group_limit};
    uint32_t params_offset = 0u;
    size_t dedup_visible = 0u;
    bool dedup_hit = ring_coalescer_.lookup(params, sizeof(params), &params_offset, &dedup_visible);
    if (dedup_hit && dedup_visible == RingWriteCoalescer::kPendingVisible) {
        dedup_hit = false;
    }
    bool wrapped = false;
    if (!dedup_hit) {
        params_offset = allocate_ring(sizeof(params), &wrapped);
    }
    const uint32_t group = device_.indirect_clamp_group(clamp, params_ring, e.args_buffer, e.count_buffer, encoder_);
    const uint32_t window = device_.allocate_indirect_window();
    note_recorded_resource(e.args_buffer);
    note_recorded_resource(e.count_buffer);
    *ring = clamp.ring;
    *out_offset = window;

    // A wrapped parameter slot may still be read by work recorded after the run's start, so a
    // wrapped execution is never moved ahead.
    if (candidate && !wrapped && encoder_.size() == size_before) {
        const size_t slot = clamp_batch_.try_join(e.args_buffer, e.count_buffer, window);
        if (slot != IndirectClampBatch::kNoSlot) {
            if (dedup_hit && dedup_visible <= slot) {
                CommandEncoder tmp;
                encode_clamp_pass(tmp, clamp.pipeline, params_ring, params_offset, params, group, window, count,
                                  /*emit_params_write=*/false, /*pad_if_elided=*/true);
                if (tmp.size() == kIndirectClampSlotBytes && encoder_.patch(slot, tmp.data(), tmp.size())) {
                    ring_coalescer_.note_dedup_hit();
                    ++stats_.indirect_clamps_batched;
                    return true;
                }
            } else if (!dedup_hit) {
                CommandEncoder tmp;
                encode_clamp_pass(tmp, clamp.pipeline, params_ring, params_offset, params, group, window, count);
                if (tmp.size() == kIndirectClampSlotBytes && encoder_.patch(slot, tmp.data(), tmp.size())) {
                    ring_coalescer_.record_external_write(params, sizeof(params), params_offset,
                                                          slot + kClampParamsWritePacketBytes);
                    ++stats_.indirect_clamps_batched;
                    return true;
                }
            }
            // Unreachable while the slot size is fixed; keep the stream correct regardless.
            clamp_batch_.close();
        }
    }
    if (dispatch_candidate && !wrapped && encoder_.size() == size_before &&
        (!dedup_hit || dedup_visible <= dispatch_clamp_batch_.next_slot_offset())) {
        const size_t slot =
            dispatch_clamp_batch_.try_join(e.args_buffer, e.count_buffer, window, clamp.pipeline);
        if (slot != DispatchClampBatch::kNoSlot) {
            CommandEncoder tmp;
            encode_dispatch_clamp_slot(tmp, params_ring, params_offset, params, group, window, count,
                                       /*emit_params_write=*/!dedup_hit);
            if (tmp.size() == kDispatchClampSlotBytes && encoder_.patch(slot, tmp.data(), tmp.size())) {
                if (dedup_hit) {
                    ring_coalescer_.note_dedup_hit();
                } else {
                    ring_coalescer_.record_external_write(params, sizeof(params), params_offset,
                                                          slot + kClampParamsWritePacketBytes);
                }
                ++stats_.indirect_clamps_batched;
                return true;
            }
            dispatch_clamp_batch_.close();
        }
    }
    if (candidate || dispatch_candidate) {
        end_pass();
    }
    if (dedup_hit) {
        ring_coalescer_.note_dedup_hit();
        encode_clamp_pass(encoder_, clamp.pipeline, params_ring, params_offset, params, group, window, count,
                          /*emit_params_write=*/false, /*pad_if_elided=*/false);
    } else {
        const size_t before_wb = encoder_.size();
        encode_clamp_pass(encoder_, clamp.pipeline, params_ring, params_offset, params, group, window, count);
        ring_coalescer_.record_external_write(params, sizeof(params), params_offset,
                                              before_wb + kClampParamsWritePacketBytes);
    }
    if (split_readback_ready) {
        GpuReadbackBufferPayload rb{};  // the oversize counters, for the boot report (never waited on)
        rb.buffer_id = clamp.stats;
        rb.size = indirect_split::kStatsWords * 4u;
        rb.seq = indirect_split::readback().issue(&rb.dst_addr, &rb.done_addr);
        Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), clamp.stats, kGpuPacketFlagNonBlockingReadback);
    }
    // The clamp pass ran inside the open compute pass and bound only group 0: preserve groups 1..3
    // when the compute pass stays open (no split readback ended it).
    compute_pipeline_bound_ = 0;
    if (split_readback_ready || !compute_pass_valid_ || compute_groups_.empty()) {
        compute_groups_.clear();
        if (split_readback_ready) {
            compute_pass_valid_ = false;
        }
    } else {
        compute_groups_[0].bind_group_id = 0;
        compute_groups_[0].clear_offsets();
        compute_groups_[0].member = 0;
    }
    if (batchable) {
        const size_t reserve_at = encoder_.size();
        for (uint32_t i = 1; i < kIndirectClampBatchSize; ++i) {
            encoder_.nop_padded(kIndirectClampSlotBytes - static_cast<uint32_t>(sizeof(GpuPacketHeader)));
        }
        clamp_batch_.begin(reserve_at, kIndirectClampSlotBytes, encoder_.size(), window);
    } else if (dispatch_batchable && !split_readback_ready) {
        const size_t reserve_at = encoder_.size();
        for (uint32_t i = 1; i < kDispatchClampBatchSize; ++i) {
            encoder_.nop_padded(kDispatchClampSlotBytes - static_cast<uint32_t>(sizeof(GpuPacketHeader)));
        }
        dispatch_clamp_batch_.begin(reserve_at, kDispatchClampSlotBytes, encoder_.size(), window, clamp.pipeline,
                                    clamp.ring);
    }
    return true;
}

bool CommandListBridge::ExecuteIndirect(const IndirectExecution& e) {
    last_indirect_skip_ = IndirectSkipReason::None;
    if (!writable()) {
        last_indirect_skip_ = IndirectSkipReason::BridgeNotWritable;
        return false;
    }
    const uint32_t record = e.kind == IndirectKind::DrawIndexed                                        ? 20u
                            : e.kind == IndirectKind::Dispatch || e.kind == IndirectKind::DispatchMesh ? 12u
                                                                                                       : 16u;
    const uint32_t out_record =
        (e.kind == IndirectKind::DrawIndexed && e.rect_list_indexed_expand) ? 16u : indirect_output_bytes(e.kind);
    const auto skip = [&](IndirectSkipReason reason) {
        last_indirect_skip_ = reason;
        ++stats_.indirect_skipped;
        diagnostics_ |= BridgeDiag::DrawSkipped;
        return false;
    };
    const bool constants = e.constant_count != 0;
    if (constants && e.constant_count > kMaxIndirectRootConstants) {
        return skip(IndirectSkipReason::BridgeBadConstants);
    }
    for (uint32_t j = 0; j < e.constant_count && j < kMaxIndirectRootConstants; ++j) {
        const IndirectRootConstant& c = e.constants[j];
        if (c.root_parameter >= d3d::kMaxRootParameters || c.num_words == 0 || c.dest_word >= 64u ||
            c.num_words > 64u - c.dest_word || c.record_word + c.num_words > e.work_word) {
            return skip(IndirectSkipReason::BridgeBadConstants);
        }
    }
    if (e.args_buffer == 0 || e.stride < e.work_word * 4u + record || e.stride % 4u != 0 || e.args_offset % 4u != 0 ||
        e.count_offset % 4u != 0 || e.args_offset / 4u > 0xFFFFFFFFull || e.count_offset / 4u > 0xFFFFFFFFull) {
        return skip(IndirectSkipReason::BridgeBadArgs);
    }
    if (e.max_count == 0) {
        ++stats_.indirect_executions;
        return true;  // no commands
    }
    uint32_t count = std::min(e.max_count, kMaxIndirectCommands);
    if (constants) {
        count = std::min(count, indirect_constants_max_commands(e.constant_count));
        if (indirect_constants_chunk_bytes(e.constant_count, count) > device_.options().root_constant_ring_bytes) {
            return skip(IndirectSkipReason::BridgeConstantsTooLarge);
        }
    }
    if (e.kind == IndirectKind::DispatchMesh) {
        if (mesh_pso_ == nullptr || mesh_max_groups(mesh_pso_->output_) == 0) {
            ++stats_.mesh_skipped;
            return skip(IndirectSkipReason::BridgeMeshNoPipeline);
        }
        device_.ensure_mesh_pipeline_materialized(mesh_pso_);
        if (mesh_pso_->stage_ == nullptr || mesh_pso_->stage_->pipeline_id_ == 0) {
            ++stats_.mesh_skipped;
            return skip(IndirectSkipReason::BridgeMeshNotMaterialized);
        }
    } else if (e.kind == IndirectKind::Dispatch) {
        if (compute_pso_ == nullptr || compute_pso_->pipeline_id_ == 0) {
            diagnostics_ |= BridgeDiag::NoComputePipeline;
            return skip(IndirectSkipReason::BridgeNoComputePipeline);
        }
    } else if (graphics_pso_ == nullptr) {
        return skip(IndirectSkipReason::BridgeNoGraphicsPipeline);
    } else if (e.kind == IndirectKind::DrawIndexed && index_buffer_.buffer_id == 0) {
        return skip(IndirectSkipReason::BridgeNoIndexBuffer);
    }
    stats_.indirect_truncated += e.max_count - count;
    uint32_t ring = 0;
    uint32_t base = 0;
    uint32_t constants_chunk = 0;
    uint32_t constants_window = 0;
    if (constants && !emit_indirect_constants(e, count, &constants_chunk, &constants_window)) {
        return skip(IndirectSkipReason::BridgeConstantsEmitFailed);
    }
    const bool rect_list_expand = e.kind == IndirectKind::Draw && is_rect_list_expanded_draw();
    if (writer_trace::global().enabled()) {
        trace_indirect_sample(e);
    }
    // Selective oversize indirect dispatch splitting (on by default; PG6_INDIRECT_SPLIT=0 disables):
    // shaders observed with valid 65535 < max_x <= kMaxBogusDim run as chained 256-byte slots.
    const uint64_t cs_shader = compute_pso_ != nullptr ? compute_pso_->key_.cs_shader : 0ull;
    const uint32_t split_slots = e.kind == IndirectKind::Dispatch
                                     ? indirect_split::slots_for_shader(cs_shader, count, kIndirectWindowBytes)
                                     : 0u;
    emit_indirect_clamp(e, count, &ring, &base, rect_list_expand, split_slots);
    if (e.kind == IndirectKind::DispatchMesh) {
        auto& overrides = root_override_[static_cast<uint32_t>(d3d::BindPoint::Graphics) & 1u];
        const uint32_t first_slot = constants ? 4u * indirect_constants_first_slot_word(e.constant_count) : 0u;
        std::vector<StorageRedirect> active_mesh_redirects;
        bool ok = true;
        for (uint32_t i = 0; i < count && ok; ++i) {
            if (constants) {
                for (uint32_t j = 0; j < e.constant_count; ++j)
                    overrides[e.constants[j].root_parameter] = {constants_chunk + first_slot + (i * e.constant_count + j) * 256u, true};
            }
            const uint64_t at = uint64_t{base} + uint64_t{i} * out_record;
            ok = prepare_mesh_stage();
            if (ok) {
                ComputePipelineState* stage = mesh_pso_->stage_.get();
                mesh_compute_prologue(stage, /*copy_in_write_only=*/true, &active_mesh_redirects);
                encoder_.indirect(GpuOpcode::DispatchIndirect, ring, at);
                mesh_compute_epilogue(stage, &active_mesh_redirects);
                ok = prepare_mesh_draw();
            }
            if (ok) { encoder_.indirect(GpuOpcode::DrawIndirect, ring, at + 12u); ++stats_.mesh_dispatches; }
        }
        if (constants) { for (uint32_t j = 0; j < e.constant_count; ++j) overrides[e.constants[j].root_parameter] = {}; }
        if (!ok) { ++stats_.mesh_skipped; return skip(IndirectSkipReason::BridgeMeshPrepareFailed); }
        if (constants) { ++stats_.indirect_constant_executions; stats_.indirect_constant_commands += count; }
        stats_.indirect_commands += count;
        ++stats_.indirect_executions;
        return true;
    }
    GpuOpcode opcode = GpuOpcode::DispatchIndirect;
    const d3d::BindPoint bind_point = e.kind == IndirectKind::Dispatch ? d3d::BindPoint::Compute
                                                                       : d3d::BindPoint::Graphics;
    std::vector<StorageRedirect> active_redirects;
    ComputePipelineState* prepared_compute_state = nullptr;
    IndirectSkipReason prepare_failure = IndirectSkipReason::None;
    // Readies the pipeline and bindings for the next command (once for the whole execution unless
    // the commands bind different root constants).
    const auto prepare = [&]() -> bool {
        if (e.kind == IndirectKind::Dispatch) {
            const uint64_t rt_skipped_before = stats_.rt_skipped;
            prepared_compute_state = prepare_compute_dispatch();
            if (prepared_compute_state == nullptr) {
                prepare_failure = stats_.rt_skipped != rt_skipped_before ? IndirectSkipReason::BridgeRtSkipped
                                                                         : IndirectSkipReason::BridgeComputePrepareFailed;
                return false;
            }
            if (drop_null_storage_dispatch(prepared_compute_state->pipeline_id_)) {
                pending_st_spill_active_ = false; pending_st_spill_slice_ = {};
                prepare_failure = IndirectSkipReason::BridgeNullStorage;
                trace_compute_writes(prepared_compute_state, true, false);
                return false;
            }
            trace_compute_writes(prepared_compute_state, true, true);
            // #482: storage bindings redirected to an intermediate texture (format conversion,
            // renderable color fallback, or depth/stencil twin). Copy in before DispatchIndirect
            // — including WriteOnly redirects, because GPU-driven indirect workgroup counts may be
            // zero or sparse — then re-bind the stage's compute pipeline and bind groups.
            collect_active_compute_redirects(compute_groups_, redirects_, &active_redirects);
            note_redirects_used(active_redirects);
            const bool copied_in = emit_compute_redirects_in(
                active_redirects,
                /*copy_in_write_only=*/true,
                [this](const StorageRedirect& r) { return emit_stencil_twin_in(r); },
                [this](const StorageRedirect& r) { return emit_depth_twin_in(r); },
                [this](const StorageRedirect& r) { emit_storage_conversion(r, true); });
            if (emit_home_copies(true) || copied_in) {
                rebind_compute_stage(prepared_compute_state, bind_point);
            }
            if (dispatch_clamp_batch_.open()) {
                if (prepared_compute_state->layout_ == nullptr || prepared_compute_state->layout_->dyn_heap) {
                    dispatch_clamp_batch_.note_unknown_uav_write();
                } else {
                    for (const BoundGroup& bg : compute_groups_) {
                        if (bg.writable_storage.overflow) {
                            dispatch_clamp_batch_.note_unknown_uav_write();
                            break;
                        }
                        for (uint8_t wi = 0; wi < bg.writable_storage.count; ++wi) {
                            dispatch_clamp_batch_.note_buffer_written(bg.writable_storage.ids[wi]);
                        }
                    }
                }
            }
            return true;
        }
        if (!prepare_render_draw()) {
            prepare_failure = IndirectSkipReason::BridgeRenderPrepareFailed;
            return false;
        }
        apply_input_assembler(e.kind == IndirectKind::DrawIndexed && !e.rect_list_indexed_expand);
        return true;
    };
    const auto finish_compute_dispatch = [&]() {
        const bool homes_out = emit_home_copies(false);
        if (!pending_writer_samples_.empty()) {
            trace_writer_after();
        }
        record_compute_written_textures(compute_groups_, &dispatch_written_);
        flush_st_spill();
        if (prepared_compute_state != nullptr && prepared_compute_state->layout_ != nullptr &&
            prepared_compute_state->layout_->rt_arena) {
            GpuReadbackBufferPayload rb{};
            uint32_t stats_buffer = 0;
            if (device_.rt_fault_readback_begin(&rb, &stats_buffer)) {
                Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), stats_buffer, kGpuPacketFlagNonBlockingReadback);
            }
        }
        emit_compute_redirects_out(
            active_redirects,
            [this](const StorageRedirect& r) {
                for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
                    stencil_twin_.note_twin_written(r.texture, r.mip, layer);
                }
                stencil_twin_flush_[r.texture] = r;
                emit_stencil_twin_out(r);
            },
            [this](const StorageRedirect& r) {
                for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
                    depth_twin_.note_twin_written(r.texture, r.mip, layer);
                }
                depth_twin_flush_[r.texture] = r;
                emit_depth_twin_out(r);
            },
            [this](const StorageRedirect& r) { emit_storage_conversion(r, false); });
        if (!active_redirects.empty() || homes_out) {
            compute_pipeline_bound_ = 0;
            compute_groups_.clear();
            active_redirects.clear();
        }
    };
    if (e.kind != IndirectKind::Dispatch) {
        opcode = (e.kind == IndirectKind::DrawIndexed && !e.rect_list_indexed_expand) ? GpuOpcode::DrawIndexedIndirect
                                                                                       : GpuOpcode::DrawIndirect;
    }
    // Xbox DI_PT_RECTLIST (topology 17) has no WebGPU equivalent: prepare the render pipeline as
    // TriangleList (matching prepare_mesh_draw and avoiding PipelineDiag::InvalidEnumValue) and
    // restore the guest topology on scope exit. When the VS has rect_list_expanded == true (PR
    // #2752), emit_indirect_clamp above ran with p.kind == 4u to expand 3-vertex rects to 6.
    RectListTopologyGuard rect_list_guard{tracker_};
    if (e.kind == IndirectKind::Draw || e.kind == IndirectKind::DrawIndexed) {
        const pso::D3DPrimitiveTopology cur = tracker_.variant_state().topology;
        if (static_cast<uint32_t>(cur) == kD3DTopologyRectList) {
            rect_list_guard.saved = cur;
            rect_list_guard.active = true;
            tracker_.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        }
    }
    const auto emit_command = [&](uint32_t i) {
        if (split_slots == 0) {
            encoder_.indirect(opcode, ring, uint64_t{base} + uint64_t{i} * out_record);
            return;
        }
        const uint64_t at = uint64_t{base} + uint64_t{i} * split_slots * indirect_split::kSlotBytes;
        for (uint32_t k = 0; k < split_slots; ++k) {
            encoder_.indirect(opcode, ring, at + uint64_t{k} * indirect_split::kSlotBytes);
        }
    };
    if (split_slots != 0) {
        indirect_split::note_split_execution(count * split_slots);
    }
    if (!constants) {
        if (!prepare()) {
            return skip(prepare_failure);
        }
        for (uint32_t i = 0; i < count; ++i) {
            emit_command(i);
        }
        if (e.kind == IndirectKind::Dispatch) {
            finish_compute_dispatch();
        }
    } else {
        auto& overrides = root_override_[static_cast<uint32_t>(bind_point) & 1u];
        const uint32_t first_slot = 4u * indirect_constants_first_slot_word(e.constant_count);
        bool ok = true;
        for (uint32_t i = 0; i < count && ok; ++i) {
            for (uint32_t j = 0; j < e.constant_count; ++j) {
                overrides[e.constants[j].root_parameter] = {
                    constants_chunk + first_slot + (i * e.constant_count + j) * 256u, true};
            }
            ok = prepare();
            if (ok) {
                emit_command(i);
                if (e.kind == IndirectKind::Dispatch) {
                    finish_compute_dispatch();
                }
            }
        }
        for (uint32_t j = 0; j < e.constant_count; ++j) {
            overrides[e.constants[j].root_parameter] = {};
        }
        if (!ok) {
            return skip(prepare_failure);
        }
        ++stats_.indirect_constant_executions;
        stats_.indirect_constant_commands += count;
    }
    stats_.indirect_commands += count;
    ++stats_.indirect_executions;
    return true;
}

bool CommandListBridge::emit_indirect_constants(const IndirectExecution& e, uint32_t count, uint32_t* chunk_offset,
                                                uint32_t* window_bytes) {
    // The compute pass must not share a render pass.
    clamp_batch_.close();
    dispatch_clamp_batch_.close();
    tracker_.flush_pending_clears();
    tracker_.end_render_pass();
    drain_events();
    const d3d::BindPoint bind_point = e.kind == IndirectKind::Dispatch ? d3d::BindPoint::Compute
                                                                       : d3d::BindPoint::Graphics;
    const uint32_t nargs = e.constant_count;
    const uint32_t bytes = indirect_constants_chunk_bytes(nargs, count);
    uint32_t window = 4096;
    while (window < bytes) {
        window <<= 1;
    }
    window = std::min(window, kIndirectConstantsMaxBytes);
    const uint32_t ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t offset = allocate_ring(window);
    // Header and base values (the parameters' current values), uploaded with the chunk start.
    std::vector<uint32_t> head(indirect_constants_first_slot_word(nargs), 0u);
    head[0] = static_cast<uint32_t>(e.args_offset / 4u);
    head[1] = e.stride / 4u;
    head[2] = count;
    head[3] = static_cast<uint32_t>(e.count_offset / 4u);
    head[4] = e.count_buffer != 0 ? 1u : 0u;
    head[5] = nargs;
    head[6] = indirect_constants_first_slot_word(nargs);
    head[7] = e.work_word + (e.kind == IndirectKind::DrawIndexed ? 5u : e.kind == IndirectKind::Draw ? 4u : 3u);
    for (uint32_t j = 0; j < nargs; ++j) {
        const IndirectRootConstant& c = e.constants[j];
        head[8 + 4 * j] = c.record_word;
        head[9 + 4 * j] = c.dest_word;
        head[10 + 4 * j] = c.num_words;
        const std::span<const uint32_t> values = root_args_.root_constants(bind_point, c.root_parameter);
        std::copy_n(values.begin(), std::min<size_t>(values.size(), 64u), head.begin() + 64 + 64 * j);
    }
    encoder_.write_buffer(ring, offset, head.data(), static_cast<uint32_t>(head.size() * 4u));
    const StateBridgeDevice::IndirectConstants pass = device_.indirect_constants(encoder_);
    const uint32_t group =
        device_.indirect_constants_group(pass, ring, e.args_buffer, e.count_buffer, window, encoder_);
    note_recorded_resource(e.args_buffer);
    note_recorded_resource(e.count_buffer);
    encoder_.set_compute_pipeline(pass.pipeline);
    const GpuSetBindGroup2Payload set{0u, group, 1u, 0u};
    encoder_.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set), &offset, sizeof(offset));
    encoder_.dispatch_compute((count + 63u) / 64u, 1, 1);
    // The constants pass ran inside the open compute pass and bound only group 0: preserve groups 1..3.
    compute_pipeline_bound_ = 0;
    if (!compute_pass_valid_ || compute_groups_.empty()) {
        compute_groups_.clear();
    } else {
        compute_groups_[0].bind_group_id = 0;
        compute_groups_[0].clear_offsets();
        compute_groups_[0].member = 0;
    }
    *chunk_offset = offset;
    *window_bytes = window;
    return true;
}

void CommandListBridge::ResourceBarrier(uint32_t num_barriers, const d3d::ResourceBarrier* barriers) {
    if (!writable()) {
        return;
    }
    dispatch_clamp_batch_.note_barrier();
    tex_sync_dedup_.clear();
    const barrier_filter::BarrierAction action =
        barrier_filter::analyze_barriers(num_barriers, barriers, tracker_.in_render_pass(), pass_resources_);
    if (action.flush_all_clears) {
        tracker_.flush_pending_clears();
    } else if (action.has_specific_clear_ids()) {
        struct ClearMatchCtx {
            const barrier_filter::BarrierAction* action;
            const StateBridgeDevice* device;
        } ctx{&action, &device_};
        tracker_.flush_pending_clears_matching(
            [](uint32_t view_id, uint32_t resource_id, void* raw) -> bool {
                const auto* c = static_cast<const ClearMatchCtx*>(raw);
                if (resource_id != 0u && c->action->matches_clear_id(resource_id)) {
                    return true;
                }
                if (const ViewRecord* v = c->device->view(view_id); v != nullptr) {
                    return c->action->matches_clear_id(v->resource_id) ||
                           (v->texture_id != v->resource_id && c->action->matches_clear_id(v->texture_id));
                }
                return false;
            },
            &ctx);
    }
    if (action.end_render_pass) {
        tracker_.end_render_pass();
    }
    drain_events();
    if (num_barriers != 0 && barriers != nullptr) {
        resource_states_.resource_barrier(num_barriers, barriers);
    }
}

size_t CommandListBridge::Readback(GpuOpcode opcode, const void* payload, uint32_t payload_bytes,
                                   uint32_t resource_id, uint16_t packet_flags) {
    if (!writable()) {
        return SIZE_MAX;
    }
    ring_coalescer_.flush(encoder_);
    dispatch_clamp_batch_.close();
    tracker_.flush_pending_clears();
    tracker_.end_render_pass();
    drain_events();
    flush_depth_twin(resource_id);  // the read sees what a compute stage wrote into a depth twin
    flush_stencil_twin(resource_id);
    note_recorded_resource(resource_id);
    const size_t header_at = encoder_.size();
    const size_t at = header_at + sizeof(GpuPacketHeader);
    encoder_.emit_packet(opcode, payload, payload_bytes);
    if (packet_flags != 0) {
        encoder_.patch(header_at + offsetof(GpuPacketHeader, flags), &packet_flags, sizeof(packet_flags));
    }
    compute_pipeline_bound_ = 0; compute_groups_.clear(); compute_pass_valid_ = false;
    return at;
}

void CommandListBridge::QueryPacket(GpuOpcode opcode, const void* payload, uint32_t payload_bytes,
                                    uint32_t resource_id, bool ends_pass) {
    if (!writable()) {
        return;
    }
    if (ends_pass) {
        tracker_.flush_pending_clears();
        tracker_.end_render_pass();
    }
    drain_events();
    if (resource_id != 0) {
        note_recorded_resource(resource_id);
    }
    encoder_.emit_packet(opcode, payload, payload_bytes);
}

void CommandListBridge::WriteTexture(uint32_t texture_id, uint32_t mip_level, uint32_t origin_x, uint32_t origin_y,
                                     uint32_t origin_z, uint32_t width, uint32_t height, uint32_t depth_or_layers,
                                     uint32_t bytes_per_row, uint32_t rows_per_image, const void* data,
                                     uint32_t data_len) {
    if (!writable()) {
        return;
    }
    tex_sync_dedup_.invalidate(texture_id);
    note_recorded_resource(texture_id);
    // A texture write into a depth plane leaves a colour twin of it behind.
    depth_twin_.note_depth_written(texture_id, mip_level, 1, origin_z, std::max(depth_or_layers, 1u));
    stencil_twin_.note_depth_written(texture_id, mip_level, 1, origin_z, std::max(depth_or_layers, 1u));
    if (!device_.translate_host_mip(texture_id, &mip_level)) {
        return;  // a level the capped host texture lacks (gpu/texture_budget.h)
    }
    encoder_.write_texture(texture_id, mip_level, origin_x, origin_y, origin_z, width, height, depth_or_layers,
                           bytes_per_row, rows_per_image, data, data_len);
}

}  // namespace playgta6::gpu::bridge
