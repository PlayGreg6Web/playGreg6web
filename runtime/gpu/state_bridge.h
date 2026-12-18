#pragma once

// D3D12 command-list state -> GPU packet ABI v2 bridge.
//
// Drives the G7 PSO cache / output-merger tracker (pso_cache.h) and the G6 descriptor heap / root
// signature / bind group / resource state library (descriptor_heap.h) from one per-command-list API
// that the d3d12_xs shim layer calls, and emits the resulting packets (docs/gpu_commands.md v2)
// through CommandEncoder.
//
//   d3d12_xs shim --> CommandListBridge --+--> pso::CommandListStateTracker --StateEvents--+
//                                         +--> d3d12_state::RootArgumentState / BindGroupCache +--> packets
//                                         +--> d3d12_state::CommandListStateTracker (barriers)  |
//                     StateBridgeDevice (shared): PipelineCache, layouts, samplers, views, VA map
//
// Packet emission model
// ---------------------
// * Device-level objects (bind group layouts, pipeline layouts, pipelines, samplers, the root
//   constant ring buffer) are created once per device and their creation packet is written into the
//   stream of the command list that first needs them. Streams must therefore be executed in an order
//   where that list runs first (true for a single recording thread; with several recording threads the
//   submitter must preserve recording order, the same limitation G7's PipelineCache has).
// * Bind groups are per command list (G6 BindGroupCache) and are created, re-created and retired
//   (DestroyResource) in the list's own stream.
// * WebGPU resets pipeline, bind groups, vertex/index buffers and dynamic state at every pass begin;
//   the bridge re-emits whatever a draw needs after each BeginRenderPass.
//
// Ids
// ---
// All packet-level ids come from one allocator shared with the d3d12_xs device (BridgeOptions::
// id_allocator), so pipelines, layouts, samplers and bind groups never collide with buffers/textures.
// View ids handed to G7 are bridge-internal (they never appear in packets).
//
// Threading: StateBridgeDevice is thread-safe; CommandListBridge belongs to one recording thread.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/barrier_pass_filter.h"
#include "gpu/bind_group_budget.h"
#include "gpu/bind_group_hot_meta.h"
#include "gpu/cmd_encoder.h"
#include "gpu/copy_params_cache.h"
#include "gpu/d3d12_xs.h"
#include "gpu/depth_twin.h"
#include "gpu/eager_pso.h"
#include "gpu/descriptor_heap.h"
#include "gpu/dynamic_cbv_offsets.h"
#include "gpu/indirect_clamp_batch.h"
#include "gpu/indirect_dispatch_clamp_batch.h"
#include "gpu/ring_write_coalescer.h"
#include "gpu/indirect_dispatch_split.h"
#include "gpu/indirect_skip_table.h"
#include "gpu/mesh_interstage_remap.h"
#include "gpu/pso_cache.h"
#include "gpu/recorded_resource_counts.h"
#include "gpu/ring_span_guard.h"
#include "gpu/dyn_heap_bridge.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/ro_pack_direct.h"
#include "gpu/rt_arena.h"
#include "gpu/uav_clear_bridge.h"
#include "gpu/ro_pack_reuse.h"
#include "gpu/rt_residency.h"
#include "gpu/st_spill_bridge.h"
#include "gpu/state_bridge_lockfree_hot.h"
#include "gpu/state_bridge_prune.h"
#include "gpu/texture_va_lookup.h"
#include "gpu/atomic_image_redirect.h"
#include "gpu/sbuf_stride_table.h"
#include "gpu/uav_draw_target.h"

namespace playgta6::gpu {
struct PrewarmPipelineDesc;  // prewarm_pipeline_desc.h
}

namespace playgta6::gpu::writer_trace {
struct WriterSample;
}  // namespace playgta6::gpu::writer_trace

namespace playgta6::gpu::bridge {
enum class DepthTwinEncoding : uint8_t;

namespace pso = playgta6::gpu::pso;
namespace d3d = playgta6::gpu::d3d12_state;

// =====================================================================================================
// Seam conversions between the G5 (d3d12_xs / ABI v1), G6 (d3d12_state) and G7 (pso) type families.
// =====================================================================================================

// v1 GpuIndexFormat (SetIndexBuffer) <-> G7 / key index format code.
pso::WgpuIndexFormat to_wgpu_index_format(GpuIndexFormat format) noexcept;
// D3D_PRIMITIVE_TOPOLOGY -> GpuPrimitiveTopology (*exact is false for fan/adjacency/patch/invalid).
GpuPrimitiveTopology to_gpu_primitive_topology(pso::D3DPrimitiveTopology topology, bool* exact = nullptr) noexcept;
bool is_strip_topology(GpuPrimitiveTopology topology) noexcept;
bool is_strip_topology(pso::WgpuPrimitiveTopology topology) noexcept;
// Resolves WebGPU primitive.stripIndexFormat: Undefined for list topologies; for strip topologies,
// prefers the bound index buffer format, else falls back to the PSO's IBStripCutValue.
pso::WgpuIndexFormat resolve_strip_index_format(
    pso::WgpuPrimitiveTopology topology,
    pso::WgpuIndexFormat bound_index_format,
    pso::D3D12IndexBufferStripCutValue strip_cut = pso::D3D12IndexBufferStripCutValue::Disabled) noexcept;
// Sanitizes depth-bias float parameters (NaN, +/-Inf, -0.0f -> +0.0f).
float sanitize_depth_bias_float(float value) noexcept;
uint32_t sanitize_depth_bias_bits(float value) noexcept;
// Sanitizes a GpuRenderPipelineKey against WebGPU validation rules (depth bias, 8-MRT blendable/
// integer guards, stencil aspect/masks, stripIndexFormat) before packet emission. Returns true
// when any field was adjusted.
bool sanitize_render_pipeline_key(GpuRenderPipelineKey* key, uint32_t features) noexcept;

// Compatible WebGPU viewFormats list for a texture format (sRGB <-> linear sibling pairs for
// RGBA8, BGRA8, BC1, BC2, BC3, BC7; matches GpuCreateTexture2Payload::view_formats capacity).
struct CompatibleViewFormats {
    uint8_t count = 0;
    std::array<pso::WgpuTextureFormat, 8> formats{};
};
CompatibleViewFormats compatible_view_formats(pso::WgpuTextureFormat format) noexcept;
CompatibleViewFormats compatible_view_formats_for_dxgi(pso::DxgiFormat dxgi_format,
                                                       pso::FormatUsage usage,
                                                       uint32_t features) noexcept;
// True when `view_format` is valid for a GPUTextureView of a texture created with `texture_format`:
// Undefined (default), identical, or the sRGB <-> linear sibling pair.
bool is_compatible_view_format(pso::WgpuTextureFormat texture_format,
                               pso::WgpuTextureFormat view_format) noexcept;
bool is_srgb_format(pso::WgpuTextureFormat format) noexcept;
bool is_hdr_color_format(pso::DxgiFormat format) noexcept;
bool is_depth_stencil_dxgi_format(pso::DxgiFormat format) noexcept;

// Result of resolving a sampled (SRV) view format against its backing texture's DXGI format:
// handles HDR formats, depth/typeless-depth SRV siblings (R32_FLOAT/R16_UNORM/R24_UNORM_X8/
// X24_G8/R32_FLOAT_X8X24/X32_G8X24 -> depth format + DepthOnly/StencilOnly aspect), and sRGB <->
// linear view aliasing validation.
struct ResolvedViewFormat {
    pso::WgpuTextureFormat format = pso::WgpuTextureFormat::Undefined;
    pso::WgpuTextureAspect aspect = pso::WgpuTextureAspect::All;
    bool srgb_aliased = false;
    bool depth_sibling = false;
    bool fallback_to_base = false;
};
ResolvedViewFormat resolve_sampled_view_format(pso::DxgiFormat texture_dxgi,
                                               pso::DxgiFormat view_dxgi,
                                               bool sampled_only,
                                               uint32_t features,
                                               bool is_depth_resource = false) noexcept;

// Deterministic zero-alloc FNV-1a 64-bit / SplitMix64 hashing utilities for hot-path caches.
uint64_t splitmix64(uint64_t x) noexcept;
uint64_t fnv1a_hash64(const void* data, size_t size, uint64_t seed = 0xcbf29ce484222325ull) noexcept;
uint64_t hash_combine64(uint64_t seed, uint64_t value) noexcept;
uint64_t hash_sampler_payload(const GpuCreateSampler2Payload& payload) noexcept;
uint64_t hash_render_pipeline_key(const GpuRenderPipelineKey& key) noexcept;

// G6 DESCRIPTOR_RANGE_TYPE-style DXGI value (uint32) -> G7 DxgiFormat.
inline constexpr pso::DxgiFormat to_dxgi(uint32_t dxgi_format) noexcept {
    return static_cast<pso::DxgiFormat>(dxgi_format);
}
// G6 SRV/UAV/RTV view dimension (D3D12_*_DIMENSION) -> GpuTextureViewDimension (Undefined when the
// view has no WebGPU equivalent or is the default view).
GpuTextureViewDimension to_view_dimension(uint32_t d3d12_view_dimension, bool* supported) noexcept;
// G6 SamplerDesc (D3D12_SAMPLER_DESC numbering) -> CreateSampler2 payload (id left 0).
GpuCreateSampler2Payload to_sampler_payload(const d3d::SamplerDesc& desc, bool* exact) noexcept;
// The sampler bound to a layout entry of `layout_sampler_type` (GpuSamplerBindingType): a
// comparison sampler (D3D12 filter reduction 1) bound where the layout, and so the shader, samples
// without comparison drops the comparison (WebGPU rejects a comparison sampler there); everything
// else is returned unchanged. *changed reports a drop.
d3d::SamplerDesc sampler_for_binding(const d3d::SamplerDesc& desc, uint8_t layout_sampler_type, bool* changed) noexcept;

// =====================================================================================================
// Registration records
// =====================================================================================================

// Texture metadata the bridge needs to resolve views (registered by the d3d12_xs device when it
// creates a texture or swapchain buffer).
struct TextureInfo {
    pso::DxgiFormat format = pso::DxgiFormat::UNKNOWN;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth_or_array_size = 1;
    uint32_t mip_levels = 1;
    uint32_t sample_count = 1;
    GpuTextureDimension dimension = GpuTextureDimension::Dim2D;
    bool swapchain = false;  // render pass attachments name kGpuSwapchainTextureId instead of the id
    // Address the texture's descriptor words carry (descriptor_words.h): its memory address on the
    // console model, or a runtime-assigned range; 0 = none.
    uint64_t gpu_va = 0;
    // Guest D3D12_TEXTURE_LAYOUT / Xbox swizzle layout (0 = unknown/linear, 1 = row-major,
    // 0x100 = XG linear, >= 0x101 = tiled console swizzle mode).
    uint32_t layout = 0;
    // Created with pso::FormatUsage::SampledOnly (never a render target): its views map with it too.
    bool sampled_only = false;
    // Created with STORAGE_BINDING usage (storage views of it are valid).
    bool storage = false;
    // Created with AllowRenderTarget / AllowDepthStencil (Resource::initialize): its host texture
    // format was mapped with RenderTarget / DepthStencil usage (which can promote formats like
    // R11G11B10_FLOAT / RGBA8_SNORM / R32_TYPELESS to a different WebGPU format than Sampled).
    bool render_target = false;
    bool depth_stencil = false;
    // Actual WebGPU texture format passed to CreateTexture2 (Undefined when omitted by tests).
    pso::WgpuTextureFormat created_format = pso::WgpuTextureFormat::Undefined;
    // G66 partly-held mip chains: first mip level from which the chain holds content (the title
    // streams only the small levels; the larger ones are unmapped or belong to another texture).
    // Sampled views start no lower than it. 0 = the whole chain is held. Set with
    // StateBridgeDevice::set_resident_mip_floor, kept when the same description is registered again.
    uint32_t resident_mip_floor = 0;
    // Texture size cap (gpu/texture_budget.h): top mip levels the host texture lacks because it was
    // allocated at the capped size (its level 0 is guest level host_mip_offset). The fields above
    // stay in guest terms; views and writes are shifted by this. Set with set_host_mip_offset.
    uint32_t host_mip_offset = 0;
};

// Shifts a view's guest mip range onto a host texture that lacks the top `offset` levels: the view
// starts no lower than guest level `offset` (at least the view's last level stays) and its base and
// count become host terms. `levels` is the guest level count; count 0 = all remaining levels.
void shift_view_to_host_mips(uint32_t levels, uint32_t offset, uint16_t* base, uint16_t* count) noexcept;

// The sampled-view mip range clamped to the held levels: `base` / `count` (count 0 = all remaining
// levels) of a view of a texture with `mip_levels` levels, raised so the view starts no lower than
// max(resident_floor, floor(min_lod_clamp)) (D3D12 ResourceMinLODClamp counts from the resource's
// level 0). At least the view's (or the chain's) last level stays. Returns true when it raised base.
bool clamp_view_to_resident_mips(uint32_t mip_levels, uint32_t resident_floor, float min_lod_clamp, uint16_t* base,
                                 uint16_t* count) noexcept;
// The first held level of a mip chain from per-subresource upload marks (index mip + slice * mips;
// non-zero = that subresource's guest memory was mapped and uploaded): the lowest level from which
// every smaller level is held in some slice. 0 when the smallest level is not held (nothing
// streamed, or levels filled on the GPU): such a chain is not clamped.
// Only a streamable (reserved/tiled) resource is clamped: for any other, an all-zero level is a
// black level the title uploaded, not a level that is not loaded, so the floor is 0.
uint32_t held_mip_floor(std::span<const uint64_t> subresource_marks, uint32_t mips, uint32_t layers,
                        bool streamable = true) noexcept;

// One binding of a bind group layout: the WebGPU layout entry plus the D3D register join key (S6
// layout-manifest.json `bindings` record). `entry.binding` and `join.binding` must match.
struct LayoutBinding {
    GpuBindGroupLayoutEntry entry{};
    d3d::ShaderBinding join{};
};

struct GroupLayoutDesc {
    uint64_t content_id = 0;  // S6 bind group layout id (0 = not from the manifest)
    std::vector<LayoutBinding> bindings; std::vector<sbuf_stride::Table> sbuf_stride_tables;
};

// The pipeline layout of one shader combination (S6 `pipelines` / `shaders` entry).
struct PipelineLayoutDesc {
    uint64_t content_id = 0;  // S6 pipeline layout id (0 = not from the manifest)
    std::vector<GroupLayoutDesc> groups;  // group 0..n-1
    // RT-class stage (reflection asked for the arena bindings): the runtime appends its own group 3
    // (rt_arena bindings 16-21) after the padded groups. Refused when `groups` has more than three.
    bool rt_arena = false;
    // Reflection `address_sources` of the RT stage (rt_residency.h): which root params / constants hold
    // guest addresses; the bridge plans residency from them before each dispatch.
    std::vector<rt_residency::AddressSource> rt_address_sources;
    // Phase 1 lossless over-limit read-only buffer mega-packing (`ro_pack`, @group(3) @binding(5)): runtime
    // appends group 3 (or merges binding 5 with rt_arena 16..21). Refused when `groups` has more than three.
    bool ro_pack = false;
    uint32_t ro_pack_visibility = 0;  // GpuShaderStageBits for @group(3) @binding(5)
    uint32_t ro_pack_direct = 0;      // direct alternates @group(3) @binding(40..) (ro_pack_direct.h)
    // Dynamic descriptor heap view (group 3, bindings 24-29, dyn_heap_bridge.h). Compute only.
    bool dyn_heap = false, dyn_heap_arena1 = false; uint8_t dyn_heap_extra_arenas = 0;
    std::vector<LayoutBinding> ro_pack_entries;  // slot 0..N-1 in ascending slot order
    // Phase 2 lossless over-limit write-only storage-texture spillover (`st_spill`,
    // @group(3) @binding(6)): runtime appends group 3 (or merges binding 6 with ro_pack binding 5
    // and/or rt_arena bindings 16..21 in group 3). Refused when `groups` has more than three.
    bool st_spill = false;
    uint32_t st_spill_visibility = 0;  // GpuShaderStageBits for @group(3) @binding(6)
    std::vector<LayoutBinding> st_spill_entries;  // slot 0..M-1 in ascending slot order
    // Procedural D3D_PRIMITIVE_TOPOLOGY_RECTLIST 6-vertex VS expansion (#663, PR #2752):
    // the vertex stage wraps 3-vertex rects into 6 vertices (2 triangles), so RECTLIST draws
    // (direct and ExecuteIndirect) expand vertex count (N / 3) * 6.
    bool rect_list_expanded = false;
    // Warm-list replay only (interning ignores them): the layout is the G66 mesh extension of the
    // pipeline layout `groups` describes (mesh_layout(base, mesh_visibility, mesh_binding_type)).
    bool mesh = false;
    uint32_t mesh_visibility = 0;
    uint8_t mesh_binding_type = 0;
};

// =====================================================================================================
// Diagnostics
// =====================================================================================================

namespace BridgeDiag {
inline constexpr uint64_t UnknownShaderModule = 1ull << 0;      // shader identity has no module id
inline constexpr uint64_t MissingPipelineLayout = 1ull << 1;    // no layout registered: "auto"
inline constexpr uint64_t RootArgumentNotSet = 1ull << 2;       // bind group skipped (draw skipped)
inline constexpr uint64_t BindGroupBuildFailed = 1ull << 3;     // other G6 lookup failure
inline constexpr uint64_t NullBinding = 1ull << 4;              // null/unresolved descriptor bound
inline constexpr uint64_t ClearFallbackDropped = 1ull << 5;     // partial-rect clear: no packet yet
inline constexpr uint64_t UsageConflict = 1ull << 6;            // WebGPU usage scope violation
inline constexpr uint64_t UnknownTexture = 1ull << 7;           // view of an unregistered texture
inline constexpr uint64_t UnsupportedViewDimension = 1ull << 8; // 1D array / MS array / 3D attachment
inline constexpr uint64_t SamplerApproximated = 1ull << 9;      // border / mirror-once / min-max filter
inline constexpr uint64_t DrawSkipped = 1ull << 10;             // see pso tracker diagnostics too
inline constexpr uint64_t RootConstantRingWrapped = 1ull << 11; // ring reused: size it per frame
inline constexpr uint64_t NoComputePipeline = 1ull << 12;       // Dispatch without a usable pipeline
inline constexpr uint64_t CommandListClosed = 1ull << 13;       // call on a closed list ignored
inline constexpr uint64_t ComponentMappingIgnored = 1ull << 14; // non-identity SRV swizzle
inline constexpr uint64_t UnalignedUniform = 1ull << 15;        // uniform binding offset % 256, not relocated
inline constexpr uint64_t UnalignedStorage = 1ull << 16;        // storage binding offset % 256, not relocated
inline constexpr uint64_t NullStorageDispatchDropped = 1ull << 18;  // a dispatch with a null writable storage binding was dropped
inline constexpr uint64_t StorageViewNoUsage = 1ull << 17;      // storage view of a texture without storage usage
                                                                // or of another format than the stage's: null
}  // namespace BridgeDiag

// =====================================================================================================
// Device-level state
// =====================================================================================================

struct BridgeOptions {
    // Shared resource id allocator (must be thread-safe, never return 0). Default: counter from 1.
    std::function<uint32_t()> id_allocator;
    // Drop dispatches that have a null writable storage binding (counted, never faked as done).
    bool drop_null_storage_dispatch = true;
    // #663: cache entries whose bind group would have the same GPU content as a live one of the same
    // list bind that group instead of creating another (CommandListBridge::emit_bind_group).
    // #3379: keep ReadOnlyStorage dynamic offsets opt-in (off by default); promoting ReadOnlyStorage
    // to HasDynamicOffset corrupts UI text & button shaders on Chrome/Dawn D3D12 while Uniform CBVs stay fast.
    bool share_bind_groups = true, dynamic_uniform_offsets = true, dynamic_storage_offsets = false;
    uint32_t features = 0;  // pso::WgpuFeature bits enabled on the WebGPU device
    // Ray tracing (docs/RAYTRACING_DESIGN.md section 5): RT-class dispatches (layouts with the arena
    // group) run when rt_enabled (on by default; PG6_RT_ENABLED=0 disables); otherwise they are skipped
    // and counted (`rt_off`). The arena is created on the first RT-class dispatch with this geometry.
    bool rt_enabled = true;
    uint32_t rt_arenas = rt_arena::kArenaCount;
    uint32_t rt_pages_per_arena = rt_arena::kDefaultBridgePagesPerArena;
    // Copies `bytes` of guest memory at the 40-bit address `addr` into `dst` (a 64 KiB page upload).
    // False: unreadable (a zero page is uploaded and counted).
    std::function<bool(uint64_t addr, void* dst, size_t bytes)> rt_page_reader;
    pso::MidPassClearPolicy mid_pass_clear = pso::MidPassClearPolicy::SplitPass;
    bool elide_unused_dynamic_state = true;
    uint32_t max_texture_dimension_2d = 8192;
    // Uniform ring for root constants (bound with dynamic offsets). Must hold one frame's worth.
    uint32_t root_constant_ring_bytes = 16u << 20;
    // Uniform-buffer bindings whose offset is not a multiple of kUniformOffsetAlignment (WebGPU's
    // minUniformBufferOffsetAlignment), or that are smaller than the stage's uniform block with no
    // room behind them in their buffer, are relocated through this hook: given the binding's GPU
    // address, its size and the size the binding must have, it returns a buffer id and an aligned
    // offset holding the same `size` bytes followed by zeros up to `binding_size` rounded to 256
    // (false: no relocation, the binding is emitted as it is and diagnosed).
    std::function<bool(uint64_t gpu_va, uint64_t size, uint64_t binding_size, uint32_t* buffer_id, uint64_t* offset)>
        relocate_uniform;
    // O36: the same for read-only storage bindings (WebGPU's minStorageBufferOffsetAlignment is 256
    // as well; Xbox structured / raw buffer views start at any element): returns a buffer id and a
    // 256-aligned offset holding the `size` bytes at `gpu_va`, refreshed when the guest writes them
    // (false: emitted as it is and diagnosed). The translated stage indexes the binding from its
    // first byte, so the view's bytes must start the binding: an aligned-down binding would need an
    // offset the stage does not take.
    std::function<bool(uint64_t gpu_va, uint64_t size, uint32_t* buffer_id, uint64_t* offset)> relocate_storage;
    // G66 (#691): bumped whenever the two hooks above hand an existing home to another range (LRU
    // eviction). A cached bind group bound to a relocated home re-resolves its relocations when it
    // changed and is re-created if one moved; otherwise it would read another draw's bytes.
    std::function<uint64_t()> relocation_epoch;
    // #663: true for a buffer holding storage relocation homes. A slot source decoding descriptor
    // memory binds these homes directly (no recorded relocation), so a memory-backed bind group
    // that binds one is rebuilt from its slots when relocation_epoch changed.
    std::function<bool(uint32_t buffer_id)> relocation_home;
    // Optional: true when each of `count` storage homes (buffer id, offset) a memory-backed bind
    // group binds is still the home it was at relocation epoch `since_epoch` (marking them used);
    // the group then skips that rebuild (its slot words are still compared). Unset: every epoch
    // change rebuilds the group.
    std::function<bool(const std::pair<uint32_t, uint64_t>* homes, size_t count, uint64_t since_epoch)>
        storage_homes_unmoved;
    // #2419: the guest GPU range a storage home (buffer id, offset) holds; a writable view of it is
    // copied in before and back out after each dispatch (storage_home_writeback.h). Unset: none.
    std::function<bool(uint32_t buffer_id, uint64_t offset, uint64_t* va, uint64_t* size)> storage_home_range;
    // Root tables in heaps this source reads are built from descriptor memory (G48): at recording,
    // and again at ExecuteCommandLists (CommandListBridge::refresh_memory_bind_groups). Not owned.
    const d3d::DescriptorSlotSource* slot_source = nullptr;
    // --dump-inputs diagnosis: draws of graphics pipelines whose VS or FS pack key is listed log how
    // each bind group entry was resolved (table base, slot, raw descriptor words, decode status,
    // what was bound) to stderr as "[slot-trace]" lines, for the first draws recorded while the
    // present count is one of `slot_trace_presents` or the one before it, and in the first 8
    // 100-present windows the pipeline draws in; and again at ExecuteCommandLists whether the slot
    // words or CBV contents changed since.
    std::vector<uint64_t> slot_trace_keys, slot_trace_presents;
    std::function<uint64_t()> present_count;  // the host's Present count (slot_trace_presents)
    // Guest texture-memory sync hook (G49b): invoked when a texture SRV is bound in a root
    // descriptor table at draw/dispatch or submission refresh time. Inspects guest memory backing
    // `resource_id` and emits WriteTexture into `encoder` for each subresource whose texels
    // changed; returns true when a WriteTexture packet was emitted.
    std::function<bool(uint32_t resource_id, CommandEncoder& encoder)> sync_texture_memory;
    std::function<uint64_t(uint32_t resource_id)> texture_sync_generation;  // optional per-tex gen for cross-draw dedup
    // Device capability (G62, #482): the consumer binds binding arrays (GpuLayoutFlags::BindingArrays /
    // GpuBindGroupFlags::BindingArrays). Off by default: lane-indexed heap windows are then refused at
    // the reflection join (counted) and no layout with binding_array_size != 0 is emitted.
    bool binding_arrays = false;
    // WebGPU device limit maxColorAttachmentBytesPerSample (G81: 128 supports full 8-MRT HDR
    // G-buffers such as RGBA16F/RGBA32F; callers may lower to 32 for strict core WebGPU validation).
    uint32_t max_color_attachment_bytes_per_sample = 128;
    // Optional device-level deferred creation hook for device-global objects (layouts, samplers,
    // root-constant ring, default VB, conversion/indirect/mesh helpers, pipelines). When set, those
    // creation packets are registered on the device by id and spliced immediately before the first
    // submitted packet that references them (from any command list, in any execution order), so
    // out-of-order execution or resetting an unexecuted list never orphans an id while keeping
    // recording side-effect-free before ExecuteCommandLists.
    std::function<void(uint32_t, CommandEncoder&)> defer_device_object;
    // Global guest-side cap on live bind groups across all command lists (#1077).
    // Unset: uses gpu::default_bind_group_budget_from_env() (default 16384).
    // 0: disables global budget eviction (tracking and telemetry remain active).
    std::optional<size_t> max_live_bind_groups;
    // Bounded mega-buffer pool geometry for `ro_pack` (@group(3) @binding(5), #2419, #663).
    ro_pack::PoolConfig ro_pack_pool{};
    // Bounded spillover buffer pool geometry for `st_spill` (@group(3) @binding(6), #2419, #663).
    st_spill::PoolConfig st_spill_pool{};
    // Bounded LRU cap on dummy R8Unorm color attachments cached for UAV-only (0-RTV/0-DSV) draws.
    size_t max_uav_dummy_targets = uav_draw_target::kDefaultMaxCachedTargets;
    pso::EvictionPolicy pipeline_cache_eviction = pso::EvictionPolicy::Retain;
};

inline constexpr uint64_t kUniformOffsetAlignment = 256;
// WebGPU's default maxUniformBufferBindingSize (also D3D12's 4096 x 16-byte constant buffer limit).
inline constexpr uint64_t kMaxUniformBindingSize = 65536;
// Bind groups one command list keeps cached across Resets (O36); see CommandListBridge::Reset.
inline constexpr size_t kMaxCachedBindGroups = 4096;
// Process-wide bound on cached bind groups over every command list (#2203): each list is bounded to
// kMaxCachedBindGroups on its own, but a title with many lists multiplied that into ~100k live Dawn
// bind groups. Above this total a list's Reset also drops the entries its last epoch did not use
// once the list holds more than kPressureCachedBindGroups.
inline constexpr uint64_t kGlobalCachedBindGroups = 24576;
inline constexpr size_t kPressureCachedBindGroups = 256;
// Bounded device-wide LRU warm pool of unreferenced immutable shared bind groups (active when
// share_bind_groups && defer_device_object); entries are evicted immediately on resource retire.
inline constexpr size_t kMaxWarmSharedBindGroups = 8192;
// Bounded LRU caps on helper copy/conversion and ExecuteIndirect bind-group caches (#1077).
inline constexpr size_t kMaxConversionBindGroups = 512;
inline constexpr size_t kMaxIndirectBindGroups = 512;

// O36 / backlog 28: process-wide gauges of live bridge-side objects (every StateBridgeDevice and
// command list), for the boot report and the plateau check of a long run.
struct BridgeLiveCounts {
    uint64_t interned_views = 0;
    uint64_t samplers = 0;
    uint64_t cached_bind_groups = 0;  // sum over command lists (also d3d12_state::descriptor_live_counts)
    uint64_t command_lists = 0;       // live CommandListBridge objects
};
BridgeLiveCounts bridge_live_counts() noexcept;

class GraphicsPipelineState;
class ComputePipelineState;

// G66: ExecuteIndirect with a single-argument command signature. The guest's argument records are
// first passed through a clamp compute pass (indirect_clamp_wgsl) that applies the count buffer,
// clamps out-of-range values and writes them compacted into a bridge-owned ring, from which one
// DrawIndirect / DrawIndexedIndirect / DispatchIndirect per command reads.
enum class IndirectKind : uint8_t {
    Draw = 0,         // 16-byte record: vertex count, instance count, first vertex, first instance
    DrawIndexed = 1,  // 20-byte record: index count, instance count, first index, base vertex, first instance
    Dispatch = 2,     // 12-byte record: thread group counts x, y, z
    // G66 mesh pipelines: 12-byte DispatchMesh record (group counts x, y, z) for the bound mesh
    // pipeline state. The clamp pass writes a 28-byte pair: a dispatch record (x, 1, 1) for the
    // mesh stage run as compute, then a draw record (x * max_primitives * 3, 1, 0, 0).
    DispatchMesh = 3,
};
// One command-signature argument that sets root constants per command (D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT):
// `num_words` 32-bit values at `record_word` of every record go to words `dest_word`.. of root
// parameter `root_parameter`. The values are read by the GPU (a compute pass writes them into the
// root-constant ring); the CPU never reads the argument buffer.
struct IndirectRootConstant {
    uint32_t root_parameter = 0;
    uint32_t dest_word = 0;
    uint32_t num_words = 0;
    uint32_t record_word = 0;
};
// Constant arguments one signature may carry (more are skipped and counted).
inline constexpr uint32_t kMaxIndirectRootConstants = 4;
// Largest root-constant chunk one execution writes (params + base values + per-command values).
inline constexpr uint32_t kIndirectConstantsMaxBytes = 256u << 10;
struct IndirectExecution {
    IndirectKind kind = IndirectKind::Draw;
    uint32_t max_count = 0;
    uint32_t stride = 0;       // command signature ByteStride
    uint32_t args_buffer = 0;  // buffer resource id
    uint64_t args_offset = 0;
    uint32_t count_buffer = 0;  // 0 = no count buffer (max_count commands)
    uint64_t count_offset = 0;
    // Signatures with root-constant arguments before the work argument: the work argument starts
    // `work_word` words into the record; `constants[0..constant_count)` change per command.
    uint32_t work_word = 0;
    uint32_t constant_count = 0;
    IndirectRootConstant constants[kMaxIndirectRootConstants] = {};
    bool rect_list_indexed_expand = false;  // expand DrawIndexed RECTLIST -> 6-vert DrawIndirect (kind 6)
};
// Commands one ExecuteIndirect emits at most (more are dropped and counted).
inline constexpr uint32_t kMaxIndirectCommands = 256;
// WebGPU's default maxComputeWorkgroupsPerDimension: dispatch arguments are clamped to it.
inline constexpr uint32_t kMaxIndirectWorkgroups = 65535;
// The clamp pass's output ring (one window of kMaxIndirectCommands records per execution).
inline constexpr uint32_t kIndirectRingBytes = 2u << 20;
inline constexpr uint32_t kIndirectWindowBytes =
    kMaxIndirectCommands * 28u > indirect_split::kWindowBytes ? kMaxIndirectCommands * 28u : indirect_split::kWindowBytes;
// Encoded size of one clamp pass (params write, pipeline, bind group, dispatch): a batch slot.
inline constexpr uint32_t kIndirectClampSlotBytes = 120;
// Clamp shader `p.kind` values for RECTLIST 6-vertex expanded DrawIndirect (4) & DrawIndexed->DrawIndirect (6).
inline constexpr uint32_t kIndirectClampKindDrawRectListExpanded = 4u;
inline constexpr uint32_t kIndirectClampKindDrawIndexedRectListExpanded = 6u;
// Clamp kinds (IndirectKind 0..3, DrawRectList 4, DispatchSplit 5, DrawIndexedRectList 6); one pipeline each.
inline constexpr uint32_t kIndirectClampKinds = 7u;
// Bytes the clamp pass writes per command of `kind` (the stride of the indirect packets' records).
uint32_t indirect_output_bytes(IndirectKind kind) noexcept;
// The clamp compute shader (entry point cs_main, workgroup size 64).
const char* indirect_clamp_wgsl() noexcept;
// The clamp for one kind: a pass whose parameters name another kind writes all zeros.
std::string indirect_clamp_wgsl_for_kind(uint32_t kind);
// The root-constant pass of an ExecuteIndirect with constant arguments (entry point cs_main,
// workgroup size 64): per command, fills one 256-byte root-constant slot per argument from the
// record (live commands) over a copy of the parameter's current values. Chunk layout (words, all
// inside one dynamic-offset window of the root-constant ring):
//   [0] source word of the first record   [1] stride in words   [2] command count
//   [3] count buffer word  [4] has count buffer  [5] argument count  [6] first per-command slot word
//   [7] record words (every argument incl. the work argument)
//   [8 + 4j .. 11 + 4j] argument j: record word, dest word, value count, 0
//   [64 + 64j ..] argument j's base values (its parameter's current values)
//   [first slot + (command * argument count + j) * 64 ..] the values command `command` binds
const char* indirect_constants_wgsl() noexcept;
// Bytes of the chunk for `count` commands of `args` constant arguments, and the slot geometry.
inline constexpr uint32_t indirect_constants_first_slot_word(uint32_t args) noexcept { return 64u + 64u * args; }
inline constexpr uint32_t indirect_constants_chunk_bytes(uint32_t args, uint32_t count) noexcept {
    return 4u * (indirect_constants_first_slot_word(args) + count * args * 64u);
}
// The most commands a chunk of `args` constant arguments holds within kIndirectConstantsMaxBytes.
inline constexpr uint32_t indirect_constants_max_commands(uint32_t args) noexcept {
    return args == 0 ? 0 : (kIndirectConstantsMaxBytes - 4u * indirect_constants_first_slot_word(args)) / (256u * args);
}
class CommandListBridge;

// ---- G66: mesh pipelines (triangle output) emulated with compute + draw ----
// A mesh pipeline state is two pipelines:
//   * the mesh stage translated to a WGSL compute module (pack stage "compute", key
//     mesh_compute_pack_key(mesh stage key), entry point cs_main, one workgroup per mesh group,
//     dispatched with the title's x, y, z; workgroup_id is SV_GroupID and the record index is
//     x + nx * (y + ny * z) from num_workgroups). Its pipeline layout is the stage's own (groups 0..2, bound
//     from the graphics root arguments) plus group kMeshOutputGroup, binding 0: the runtime's
//     output buffer (storage, read_write), one record per group (mesh_group_record_words):
//       word 0: vertex count, word 1: primitive count (SetMeshOutputCounts), words 2..3: 0,
//       then max_vertices vertices of vertex_words words (SV_Position xyzw as f32 bits, then the
//       attributes as vec4<f32> per location 0..), then max_primitives x 3 u32 local indices;
//   * a draw with a runtime vertex shader (mesh_draw_vertex_wgsl) that pulls those triangles from
//     the same buffer (group kMeshOutputGroup, read-only storage) and the title's pixel shader:
//     x * y * z groups * max_primitives * 3 vertices, unused primitives degenerate.
struct MeshOutputLayout {
    uint32_t max_vertices = 0;    // 1..256
    uint32_t max_primitives = 0;  // 1..256
    uint32_t vertex_words = 0;    // 4 (position) + 4 per attribute location (at most kMaxMeshAttributes)
};
inline constexpr uint32_t kMeshOutputGroup = 3;
// Runtime mesh output ring: 128 MiB (WebGPU 1.0 min maxStorageBufferBindingSize; ~4,096 groups @ 32 KiB).
inline constexpr uint64_t kMeshOutputBytes = 128ull << 20;
bool valid_mesh_output_layout(const MeshOutputLayout& layout) noexcept;
uint32_t mesh_group_record_words(const MeshOutputLayout& layout) noexcept;
uint32_t mesh_max_groups(const MeshOutputLayout& layout) noexcept;
inline constexpr uint64_t kMeshComputeKeySalt = 0x4d53435300000000ull;  // "MSCS"
constexpr uint64_t mesh_compute_pack_key(uint64_t mesh_stage_key) noexcept {
    return mesh_stage_key ^ kMeshComputeKeySalt;
}
// Bitmask of `@location(a)` inputs expecting `@interpolate(flat)` in a fragment WGSL module.
uint32_t extract_ps_flat_location_mask(std::string_view ps_wgsl);
std::string mesh_draw_vertex_wgsl(const MeshOutputLayout& layout, const MeshInterstageRemap* remap = nullptr, uint32_t flat_mask = 0u);
uint64_t mesh_draw_vertex_identity(const MeshOutputLayout& layout, const MeshInterstageRemap* remap = nullptr, uint32_t flat_mask = 0u) noexcept;
class MeshPipelineState;

struct ViewRecord {
    uint32_t texture_id = 0;  // packet texture id (kGpuSwapchainTextureId for swapchain buffers)
    uint32_t resource_id = 0; // runtime resource id (usage tracking)
    GpuTextureViewDesc view{};
    d3d::SubresourceRange range{};
    d3d::ResourceUsage usage = d3d::ResourceUsage::RenderTarget;
};
uint64_t hash_view_record(const ViewRecord& record) noexcept;

// Outcome of building one warm-list pipeline ahead of the title (StateBridgeDevice::prewarm_pipeline).
enum class PrewarmPipelineResult : uint8_t {
    Built,   // created and emitted ahead of the title
    Lost,    // the title created (or is creating) it, or owns a layout packet still in its own list
    Failed,  // the description could not be replayed
    FailedModule,  // a stage has no pack module
    FailedLayout,  // the pipeline layout cannot be replayed
    FailedCreate,  // the compute pipeline could not be acquired
};

class StateBridgeDevice final : public pso::DescriptorViewResolver {
public:
    // `resource_states` (optional) is the queue-level registry the per-list barrier trackers report to.
    explicit StateBridgeDevice(d3d::DescriptorHeapRegistry& heaps,
                               BridgeOptions options = {},
                               const d3d::ResourceStateRegistry* resource_states = nullptr);
    ~StateBridgeDevice() override;
    // The guest changed or released memory the RT arena may hold (no-ops without an arena).
    void rt_mark_cpu_dirty(uint64_t addr, uint64_t size);
    // Guest memory read through BridgeOptions::rt_page_reader (address-source planning, BVH walks).
    bool rt_read_guest(uint64_t addr, void* dst, size_t bytes) const;
    void rt_mark_cpu_remapped(uint64_t addr, uint64_t size);
    // The arena's counters as the boot report's "rt" block ("{}" before the first RT-class dispatch).
    std::string rt_report_json();
    StateBridgeDevice(const StateBridgeDevice&) = delete;
    StateBridgeDevice& operator=(const StateBridgeDevice&) = delete;

    // ---- Registration (called by the d3d12_xs device) ----
    void register_texture(uint32_t resource_id, const TextureInfo& info);
    // Buffer at [gpu_va, gpu_va + byte_size); `allocated_size` is padded WebGPU size (0 = byte_size).
    void register_buffer(uint32_t resource_id, uint64_t gpu_va, uint64_t byte_size, uint64_t allocated_size = 0);
    // Bytes the WebGPU buffer has (>= the guest size; 0 for an unknown buffer).
    uint64_t buffer_allocated_size(uint32_t resource_id) const;
    void unregister_resource(uint32_t resource_id);
    // unregister_resource for many ids with one bind-group invalidation pass over command lists.
    void unregister_resources(std::span<const uint32_t> resource_ids);
    // CPU upload into buffer `resource_id` at `offset`: updates dyn_heap write log & arena mirror (off: 1 relaxed load).
    void note_buffer_upload(uint32_t resource_id, uint64_t offset, const void* data, uint64_t bytes, CommandEncoder& encoder);
    // GPU-side write (CopyBufferRegion / CopyResource / home write-back) into `resource_id` for dyn_heap.
    void note_dyn_heap_gpu_write(uint32_t resource_id);
    // Shader identity (D3D12GraphicsPsoDesc::vs/ps/cs) -> CreateShaderModule id.
    void register_shader_module(uint64_t shader_identity, uint32_t module_id);
    void register_mesh_draw_vertex(uint64_t identity, const MeshOutputLayout& output, const MeshInterstageRemap* remap);
    void register_pipeline_layout(uint64_t first_shader, uint64_t second_shader, PipelineLayoutDesc layout);

    // ---- Pipeline state objects (ID3D12Device::Create*PipelineState) ----
    std::unique_ptr<GraphicsPipelineState> create_graphics_pipeline_state(
        const pso::D3D12GraphicsPsoDesc& desc,
        const d3d::RootSignature* root_signature);
    std::unique_ptr<ComputePipelineState> create_compute_pipeline_state(
        const pso::D3D12ComputePsoDesc& desc,
        const d3d::RootSignature* root_signature);
    // G66 mesh pipeline: `draw_desc` is the pipeline's graphics state with vs =
    // mesh_draw_vertex_identity(output) (its module and its (vs, ps) layout registered), no input
    // layout and triangle topology; `mesh_shader` is the identity the mesh stage's compute module
    // and (mesh_shader, 0) layout are registered under. Diagnostics as for the other states.
    std::unique_ptr<MeshPipelineState> create_mesh_pipeline_state(const pso::D3D12GraphicsPsoDesc& draw_desc,
                                                                  uint64_t mesh_shader, const MeshOutputLayout& output,
                                                                  const d3d::RootSignature* root_signature);
    // Final Release of a PSO: drops its pipeline-cache references and emits DestroyResource for the
    // pipelines the cache evicted (only with EvictUnreferenced caches).
    void release_pipeline_state(std::unique_ptr<GraphicsPipelineState> pso, CommandEncoder& encoder);
    void release_mesh_pipeline_state(std::unique_ptr<MeshPipelineState> pso, CommandEncoder& encoder);

    // ---- pso::DescriptorViewResolver over the G6 heaps ----
    uint64_t rtv_descriptor_increment() const override;
    bool resolve_rtv(uint64_t cpu_handle, pso::RenderTargetViewInfo* out) const override;
    bool resolve_dsv(uint64_t cpu_handle, pso::DepthStencilViewInfo* out) const override;
    // Texture id behind an RTV/DSV descriptor (0 if null or unknown).
    uint32_t attachment_texture(uint64_t cpu_handle, d3d::DescriptorKind kind) const {
        d3d::ViewDescriptor v{};
        return cpu_handle != 0 && resolve_view_descriptor(cpu_handle, kind, &v) ? v.resource_id : 0u;
    }

    // Resolves a CBV / root descriptor GPU virtual address (G6 GpuVaResolver contract).
    bool resolve_gpu_va(uint64_t gpu_address, d3d::GpuVaResolution* out) const;
    static bool gpu_va_trampoline(void* user, uint64_t gpu_address, d3d::GpuVaResolution* out);

    const ViewRecord* view(uint32_t view_id) const;
    pso::PipelineCache& pipeline_cache() noexcept { return *pipeline_cache_; }
    d3d::DescriptorHeapRegistry& heaps() noexcept { return heaps_; }
    const BridgeOptions& options() const noexcept { return options_; }
    // GPU address of a registered buffer (0 when unknown).
    uint64_t buffer_gpu_va(uint32_t resource_id) const;
    uint32_t allocate_id() { return options_.id_allocator(); }
    // The registered description of texture `resource_id` (false if it is not a texture).
    bool texture_info(uint32_t resource_id, TextureInfo* out) const;
    // Live texture at `gpu_va` (0 if none). When `desired_dxgi_format` or `desired_view_dimension`
    // (d3d12_state::ViewDimension) is non-zero, ranks multi-owner placed aliases by:
    // exact format > compatible typeless/format-family > dimension > recency.
    uint32_t texture_at(uint64_t gpu_va, uint32_t desired_dxgi_format = 0,
                        uint32_t desired_view_dimension = 0) const;
    // Calls fn(id, info) for every registered texture, under the resource lock (fn must not call back).
    template <class Fn>
    void for_each_texture(Fn&& fn) const {
        std::shared_lock lock(resources_mutex_);
        for (const auto& kv : textures_) fn(kv.first, kv.second);
    }
    // Calls fn(resource_id, format, plane, intermediate id, mask of the levels it was used at, census
    // samples since a dispatch / draw last used it) for every intermediate, under the objects lock (fn
    // must not call back).
    template <class Fn>
    void for_each_intermediate(Fn&& fn) const {
        std::lock_guard lock(objects_mutex_);
        for (const auto& kv : intermediates_) {
            const auto m = intermediate_use_.find(kv.second);
            const IntermediateUse u = m != intermediate_use_.end() ? m->second : IntermediateUse{};
            fn(kv.first.resource_id, kv.first.format, kv.first.plane, kv.second, u.mips, u.idle_samples);
        }
    }
    // A dispatch / draw is recorded with these intermediates bound (their conversions around it).
    void note_intermediates_used(std::span<const uint32_t> ids);
    // A census sample was taken: intermediates not used since the previous one count one more idle sample.
    void age_intermediates();
    // G66 partly-held mip chains: records the first held mip level of texture `resource_id` (from the
    // title's uploads / mappings: the levels whose memory holds content). Sampled views bound after
    // this start there; cached bind groups over the texture are re-created when it changes.
    // Returns false for an unknown texture.
    bool set_resident_mip_floor(uint32_t resource_id, uint32_t first_resident_mip);
    // Records that the host texture of `resource_id` was re-created without its top `offset` levels
    // (0 = full size). Views and cached bind groups over it are retired so they are made again
    // against the new allocation. Returns false for an unknown texture.
    bool set_host_mip_offset(uint32_t resource_id, uint32_t offset);
    // Maps guest mip `*mip` of the texture onto its host level. False when the host texture lacks
    // that level (a write to it is skipped); unknown textures map unchanged.
    bool translate_host_mip(uint32_t resource_id, uint32_t* mip) const;
    // Bumped whenever a texture's resident mip floor changes.
    uint64_t residency_epoch() const noexcept { return residency_epoch_.load(std::memory_order_acquire); }
    // G66 (#691): ids of textures / buffers unregistered since they were registered (destroyed by the
    // device: guest Release, address-texture LRU, relocation teardown). A bind group built while
    // such a resource lived still names it: a cached hit must not bind it again, as WebGPU then
    // rejects the whole submit ("Destroyed texture used in a submit"). The epoch bumps on every one.
    bool retired(uint32_t resource_id) const;
    // Fast batched retired check: lock-free false when retire_epoch() == 0, else one shared_lock.
    bool any_retired_resources(std::span<const uint32_t> resource_ids) const;
    uint64_t retire_epoch() const noexcept { return retire_epoch_.load(std::memory_order_acquire); }
    storage_home_reloc::Pool& storage_home_reloc() noexcept { return storage_home_reloc_; }
    atomic_image_redirect::Cache& atomic_image_cache() noexcept { return atomic_image_cache_; }
    uint32_t acquire_atomic_image_buffer(uint32_t texture_id, const atomic_image_redirect::Plan& plan, CommandEncoder& side);

    // ---- Native pipeline prewarm (pipeline_prewarm.h) ----
    // Pack key of a pack shader module id (0 = not a pack module); set by the Device. Needed to describe a
    // pipeline the title creates so the next run can build it ahead of time.
    void set_module_pack_key_resolver(std::function<uint64_t(uint32_t module_id)> resolver);
    // Turn the title-side hand-off on: with a warm list that carries full pipelines, title paths that
    // might meet a prewarmed object wait for an in-progress build first (see prewarm_pipeline()).
    void set_prewarm_sync(bool on) noexcept { prewarm_sync_.store(on, std::memory_order_release); }
    // Builds the host pipeline `desc` describes: interns and emits its layout, takes the pipeline from the
    // pipeline cache (the very id the title's own request for the same state gets) and emits its creation
    // packet through `submit` (called with the packets while the hand-off lock is held, so a concurrent
    // title request that sees the pipeline also sees its packets submitted). One build per pipeline.
    // Safe from any thread.
    PrewarmPipelineResult prewarm_pipeline(const PrewarmPipelineDesc& desc, uint32_t vs_module_id,
                                           uint32_t fs_module_id, uint32_t task_id,
                                           const std::function<void(CommandEncoder&)>& submit);
    // Eager PSO compile (eager_pso.h): creates the PSO's predicted pipeline now, packets through `submit`.
    void emit_eager_pipeline(GraphicsPipelineState& s, const std::function<void(CommandEncoder&)>& submit);
    void emit_eager_pipeline(ComputePipelineState& s, const std::function<void(CommandEncoder&)>& submit);

    // ---- Frame-safe resource lifetime & deferred DestroyResource (G70, #691) ----
    // Records that GPU resource `resource_id` (texture, buffer, intermediate, or bind group) is
    // referenced by commands in the current frame (since the last Present) and updates its LRU tick.
    void note_resource_used(uint32_t resource_id);
    // note_resource_used for each id in order (zeros skipped), under one lock (#663).
    void note_resources_used(std::span<const uint32_t> resource_ids);
    // Pins `resource_id` on the CommandListBridge owning `encoder` (if any) so an unexecuted list
    // protects it across advance_present_frame; falls back to note_resource_used otherwise.
    void note_encoder_resource_used(const CommandEncoder& encoder, uint32_t resource_id);
    bool is_resource_used_in_frame(uint32_t resource_id) const;
    // True when any attached unexecuted CommandListBridge recorded a reference to `resource_id`.
    // O(1) through the device-wide recorded_counts_ (one leaf shard lock, no bridge lock, #2419).
    bool is_resource_recorded(uint32_t resource_id) const;
    // How many unexecuted bridges recorded `resource_id`, and how many ids any of them recorded
    // (tests and diagnostics).
    uint32_t recorded_resource_count(uint32_t resource_id) const { return recorded_counts_.count(resource_id); }
    size_t recorded_resource_ids() const { return recorded_counts_.size(); }
    uint64_t resource_last_use_tick(uint32_t resource_id) const;
    // Holds the retire lock once across a scan over many resources (an LRU eviction loop), instead
    // of two lock round trips per candidate through is_resource_used_in_frame / resource_last_use_tick.
    // Do not call other StateBridgeDevice methods that take the retire lock while one is alive.
    class ResourceUseScan {
    public:
        explicit ResourceUseScan(const StateBridgeDevice& device)
            : device_(device), lock_(device.retire_mutex_) {}
        bool in_frame(uint32_t resource_id) const {
            return resource_id != 0 && device_.frame_used_resources_.count(resource_id) != 0;
        }
        uint64_t last_use_tick(uint32_t resource_id) const {
            if (resource_id == 0) return 0;
            const auto it = device_.resource_last_use_.find(resource_id);
            return it != device_.resource_last_use_.end() ? it->second : 0u;
        }
    private:
        const StateBridgeDevice& device_;
        std::lock_guard<std::mutex> lock_;
    };
    // Emits DestroyResource(resource_id) into `encoder`, or defers until after Present if used this frame.
    bool destroy_or_defer_resource(uint32_t resource_id, CommandEncoder& encoder);
    // Unconditionally queues `resource_id` for DestroyResource after Present (deduplicated).
    void defer_destroy_resource(uint32_t resource_id);
    // Queues runtime-owned `resource_id` for DestroyResource once no unexecuted list records it (waits
    // >=1 flush, capped at kUnrecordedDestroyMaxFlushes flushes; checked on every deferred-destroy flush).
    void defer_destroy_unrecorded(uint32_t resource_id);
    static constexpr uint64_t kUnrecordedDestroyMaxFlushes = 1200;
    // Removes pending `resource_id` from deferred queue and emits DestroyResource (bind groups only).
    bool take_deferred_destroy(uint32_t resource_id, CommandEncoder& encoder);
    // Emits DestroyResource for every deferred resource and starts a new frame window (call after Present).
    size_t flush_deferred_destroys(CommandEncoder& encoder);
    // Emits Present into `encoder`, then immediately flushes all deferred DestroyResource packets.
    void present(CommandEncoder& encoder);
    // Flushes deferred destroys when host `present_count` advances past the last seen count.
    bool advance_present_frame(uint64_t present_count, CommandEncoder& encoder);
    size_t deferred_destroy_count() const;
    uint64_t frame_flush_epoch() const noexcept { return deferred_flushes_.load(std::memory_order_acquire); }
    // Cached dummy color attachments for D3D12 UAV-only draws (0 RTV, 0 DSV).
    uav_draw_target::Target acquire_uav_dummy_target(uint32_t width, uint32_t height, CommandEncoder& encoder);
    uint64_t uav_dummy_target_epoch() const noexcept { return uav_draw_targets_.epoch(); }
    void reset_uav_dummy_targets();
    uav_draw_target::CacheStats uav_dummy_target_stats() const noexcept { return uav_draw_targets_.stats(); }

private:
    friend class CommandListBridge; friend class GraphicsPipelineState;
    friend class ComputePipelineState; friend class MeshPipelineState;
    friend struct StencilTwinDawnTestAccess;  // tests/test_native_executor.cpp
    friend struct prune::StateBridgePruner;
    friend uint64_t hash_sampler_payload(const GpuCreateSampler2Payload& payload) noexcept;
    friend uint64_t hash_view_record(const ViewRecord& record) noexcept;

    struct GroupLayoutRecord {
        uint32_t id = 0;
        uint64_t content_hash = 0;
        GpuCreateBindGroupLayoutPayload header{};
        // Per bind group entry: a binding array of N elements (binding_array_size N) is N copies of its
        // layout entry, joins[i].array_index 0..N-1 (one GpuBindGroupEntry2 each).
        std::vector<GpuBindGroupLayoutEntry> entries;
        std::vector<d3d::ShaderBinding> joins;  // same order as entries
        // The emitted GpuBindGroupLayoutEntry list: one per binding (arrays not expanded).
        std::vector<GpuBindGroupLayoutEntry> layout_entries; std::vector<sbuf_stride::Table> sbuf_stride_tables;
        bind_group_hot_meta::LayoutHotMeta hot_meta{};
        bool emitted = false, emitted_by_prewarm = false, runtime_owned = false, from_manifest = false;
    };
    struct PipelineLayoutRecord {
        uint32_t id = 0;
        uint64_t content_id = 0;
        uint64_t content_hash = 0;
        std::vector<GroupLayoutRecord*> groups;
        std::atomic<bool> emitted{false};
        bool emitted_by_prewarm = false;
        bool rt_arena = false;  // group 3 carries the runtime's RT arena bindings (16-21)
        std::vector<rt_residency::AddressSource> rt_address_sources;
        bool ro_pack = false;  // group 3 carries @binding(5) pg6_ro_pack
        uint32_t ro_pack_visibility = 0, ro_pack_direct = 0;  // + direct alternates @binding(40..)
        std::vector<LayoutBinding> ro_pack_entries;  // slot 0..N-1 in slot order
        bool dyn_heap = false, dyn_heap_arena1 = false; uint8_t dyn_heap_extra_arenas = 0;  // bindings 24-29
        bool st_spill = false;  // group 3 carries @binding(6) pg6_st_spill
        uint32_t st_spill_visibility = 0;
        std::vector<LayoutBinding> st_spill_entries;  // slot 0..M-1 in slot order
        // G66 mesh layout (mesh_layout()): the layout it extends and the output group's visibility << 8 |
        // binding type, so a warm-list entry can rebuild it from the base.
        const PipelineLayoutRecord* mesh_base = nullptr;
        uint32_t mesh_spec = 0;
    };

    // Zero-alloc deterministic POD keys for hot-path hash maps (G81).
    struct SplitMix32Hash {
        size_t operator()(uint32_t v) const noexcept { return static_cast<size_t>(splitmix64(v)); }
    };
    struct SplitMix64Hash {
        size_t operator()(uint64_t v) const noexcept { return static_cast<size_t>(splitmix64(v)); }
    };
    struct ShaderPairKey {
        uint64_t first = 0;
        uint64_t second = 0;
        bool operator==(const ShaderPairKey& o) const noexcept { return first == o.first && second == o.second; }
    };
    struct ShaderPairKeyHash {
        size_t operator()(const ShaderPairKey& k) const noexcept {
            return static_cast<size_t>(hash_combine64(splitmix64(k.first), k.second));
        }
    };
    struct SamplerKey {
        uint8_t address_u = 0;
        uint8_t address_v = 0;
        uint8_t address_w = 0;
        uint8_t mag_filter = 0;
        uint8_t min_filter = 0;
        uint8_t mipmap_filter = 0;
        uint8_t compare = 0;
        uint8_t reserved0 = 0;
        uint16_t max_anisotropy = 0;
        uint16_t reserved1 = 0;
        uint32_t lod_min_clamp_bits = 0;
        uint32_t lod_max_clamp_bits = 0;
        bool operator==(const SamplerKey& o) const noexcept {
            return address_u == o.address_u && address_v == o.address_v && address_w == o.address_w &&
                   mag_filter == o.mag_filter && min_filter == o.min_filter && mipmap_filter == o.mipmap_filter &&
                   compare == o.compare && max_anisotropy == o.max_anisotropy &&
                   lod_min_clamp_bits == o.lod_min_clamp_bits && lod_max_clamp_bits == o.lod_max_clamp_bits;
        }
    };
    struct SamplerKeyHash {
        size_t operator()(const SamplerKey& k) const noexcept {
            return static_cast<size_t>(splitmix64(fnv1a_hash64(&k, sizeof(k))));
        }
    };
    struct ViewKey {
        uint32_t texture_id = 0;
        uint32_t resource_id = 0;
        GpuTextureViewDesc view{};
        d3d::SubresourceRange range{};
        uint8_t usage = 0;
        uint8_t reserved[3] = {};
        bool operator==(const ViewKey& o) const noexcept {
            return texture_id == o.texture_id && resource_id == o.resource_id &&
                   view.format == o.view.format && view.dimension == o.view.dimension &&
                   view.aspect == o.view.aspect && view.base_mip_level == o.view.base_mip_level &&
                   view.mip_level_count == o.view.mip_level_count &&
                   view.base_array_layer == o.view.base_array_layer &&
                   view.array_layer_count == o.view.array_layer_count &&
                   range.first_mip == o.range.first_mip && range.mip_count == o.range.mip_count &&
                   range.first_slice == o.range.first_slice && range.slice_count == o.range.slice_count &&
                   range.first_plane == o.range.first_plane && range.plane_count == o.range.plane_count &&
                   usage == o.usage;
        }
    };
    struct ViewKeyHash {
        size_t operator()(const ViewKey& k) const noexcept {
            return static_cast<size_t>(splitmix64(fnv1a_hash64(&k, sizeof(k))));
        }
    };
    struct IntermediateKey {
        uint32_t resource_id = 0;
        uint8_t format = 0;
        uint8_t plane = 0;  // 0: colour / depth twin, 1: stencil twin (backlog 35)
        uint8_t reserved[2] = {};
        bool operator==(const IntermediateKey& o) const noexcept {
            return resource_id == o.resource_id && format == o.format && plane == o.plane;
        }
    };
    struct IntermediateKeyHash {
        size_t operator()(const IntermediateKey& k) const noexcept {
            return static_cast<size_t>(splitmix64((uint64_t{k.resource_id} << 16) | (uint64_t{k.plane} << 8) | k.format));
        }
    };
    struct ConversionGroupKey {
        uint32_t layout = 0;
        uint32_t src = 0;
        uint32_t dst = 0;
        uint32_t mip = 0;
        uint32_t base_layer = 0;
        uint32_t layer_count = 0;
        bool operator==(const ConversionGroupKey& o) const noexcept {
            return layout == o.layout && src == o.src && dst == o.dst && mip == o.mip &&
                   base_layer == o.base_layer && layer_count == o.layer_count;
        }
    };
    struct ConversionGroupKeyHash {
        size_t operator()(const ConversionGroupKey& k) const noexcept {
            return static_cast<size_t>(splitmix64(fnv1a_hash64(&k, sizeof(k))));
        }
    };
    struct ResourcePairKey {
        uint32_t first = 0;
        uint32_t second = 0;
        bool operator==(const ResourcePairKey& o) const noexcept { return first == o.first && second == o.second; }
    };
    struct ResourcePairKeyHash {
        size_t operator()(const ResourcePairKey& k) const noexcept {
            return static_cast<size_t>(splitmix64((uint64_t{k.first} << 32) | k.second));
        }
    };
    struct IndirectConstantsKey {
        uint32_t args = 0;
        uint32_t count = 0;
        uint32_t window_bytes = 0;
        bool operator==(const IndirectConstantsKey& o) const noexcept {
            return args == o.args && count == o.count && window_bytes == o.window_bytes;
        }
    };
    struct IndirectConstantsKeyHash {
        size_t operator()(const IndirectConstantsKey& k) const noexcept {
            return static_cast<size_t>(
                hash_combine64(splitmix64((uint64_t{k.args} << 32) | k.count), k.window_bytes));
        }
    };
    struct BoundedGroupEntry {
        uint32_t id = 0;
        uint64_t tick = 0;
    };
    struct MeshLayoutKey {
        PipelineLayoutRecord* base = nullptr;
        uint32_t spec = 0;
        bool operator==(const MeshLayoutKey& o) const noexcept { return base == o.base && spec == o.spec; }
    };
    struct MeshLayoutKeyHash {
        size_t operator()(const MeshLayoutKey& k) const noexcept {
            return static_cast<size_t>(hash_combine64(splitmix64(reinterpret_cast<uintptr_t>(k.base)), k.spec));
        }
    };
    struct RuntimeGroup3Key {
        bool rt_arena = false, ro_pack = false, st_spill = false;
        uint32_t ro_pack_visibility = 0, st_spill_visibility = 0;
        bool dyn_heap = false; uint8_t dyn_heap_extra_arenas = 0;
        uint32_t mesh_spec = 0, ro_pack_direct = 0;
        bool operator==(const RuntimeGroup3Key& o) const noexcept {
            return rt_arena == o.rt_arena && ro_pack == o.ro_pack && st_spill == o.st_spill &&
                   ro_pack_visibility == o.ro_pack_visibility && st_spill_visibility == o.st_spill_visibility &&
                   dyn_heap == o.dyn_heap && dyn_heap_extra_arenas == o.dyn_heap_extra_arenas && mesh_spec == o.mesh_spec && ro_pack_direct == o.ro_pack_direct;
        }
    };
    struct RuntimeGroup3KeyHash {
        size_t operator()(const RuntimeGroup3Key& k) const noexcept {
            const uint64_t flags = (k.rt_arena ? 1ull : 0ull) | (k.ro_pack ? 2ull : 0ull) | (k.st_spill ? 4ull : 0ull) |
                                   (k.dyn_heap ? 8ull : 0ull) | (uint64_t{k.dyn_heap_extra_arenas} << 4);
            const uint64_t h = hash_combine64(splitmix64((flags << 32) | (uint64_t{k.ro_pack_direct} << 16) | k.ro_pack_visibility), k.st_spill_visibility);
            return static_cast<size_t>(hash_combine64(h, k.mesh_spec));
        }
    };
    struct StSpillScatterGroupKey {
        uint32_t layout_id = 0;
        uint32_t spill_buffer = 0;
        uint32_t dst_texture = 0;
        uint32_t mip = 0;
        uint32_t base_layer = 0;
        uint8_t dst_format = 0;
        uint8_t view_dimension = 0;
        uint8_t reserved[2] = {};
        bool operator==(const StSpillScatterGroupKey& o) const noexcept {
            return layout_id == o.layout_id && spill_buffer == o.spill_buffer && dst_texture == o.dst_texture &&
                   mip == o.mip && base_layer == o.base_layer && dst_format == o.dst_format &&
                   view_dimension == o.view_dimension;
        }
    };
    struct StSpillScatterGroupKeyHash {
        size_t operator()(const StSpillScatterGroupKey& k) const noexcept {
            return static_cast<size_t>(splitmix64(fnv1a_hash64(&k, sizeof(k))));
        }
    };

    // #2419 / #663: Deduplicated immutable BindGroupPlan vectors shared across PSOs that share the
    // same (root signature content, interned pipeline layout, pipeline stage mask). Held via weak_ptr
    // so entries automatically expire when the last referencing PSO / command list drops its ref.
    using BindGroupPlanVec = std::vector<d3d::BindGroupPlan>;
    using SharedBindGroupPlans = std::shared_ptr<const BindGroupPlanVec>;
    struct BindGroupPlanCacheKey {
        uint64_t root_signature_hash = 0;
        const PipelineLayoutRecord* layout = nullptr;
        uint32_t pipeline_stages = 0;
        uint32_t root_signature_flags = 0;
        uint32_t root_signature_params = 0;
        uint32_t root_signature_slots = 0;
        bool operator==(const BindGroupPlanCacheKey& o) const noexcept {
            return root_signature_hash == o.root_signature_hash && layout == o.layout &&
                   pipeline_stages == o.pipeline_stages && root_signature_flags == o.root_signature_flags &&
                   root_signature_params == o.root_signature_params &&
                   root_signature_slots == o.root_signature_slots;
        }
    };
    struct BindGroupPlanCacheKeyHash {
        size_t operator()(const BindGroupPlanCacheKey& k) const noexcept {
            uint64_t h = splitmix64(k.root_signature_hash);
            h = hash_combine64(h, reinterpret_cast<uintptr_t>(k.layout));
            h = hash_combine64(h, (uint64_t{k.pipeline_stages} << 32) | k.root_signature_flags);
            h = hash_combine64(h, (uint64_t{k.root_signature_params} << 32) | k.root_signature_slots);
            return static_cast<size_t>(h);
        }
    };
    struct BindGroupPlanCache {
        mutable std::mutex mutex;
        std::unordered_map<BindGroupPlanCacheKey, std::weak_ptr<const BindGroupPlanVec>, BindGroupPlanCacheKeyHash>
            entries;
    };

    // #2419 / #663: Deduplicated graphics render state held by lazy MeshPipelineState objects until
    // first DispatchMesh materializes their GraphicsPipelineState. Held via weak_ptr so unused states
    // expire automatically when their mesh PSOs materialize or are destroyed.
    struct MeshDrawState {
        uint64_t ds = 0;
        uint64_t hs = 0;
        uint64_t gs = 0;
        uint64_t as = 0;
        uint64_t ms = 0;
        uint32_t ps_output_mask = 0xFFu;
        bool stream_output_enabled = false;
        pso::D3D12BlendDesc blend_state{};
        uint32_t sample_mask = pso::kD3D12DefaultSampleMask;
        pso::D3D12RasterizerDesc rasterizer_state{};
        pso::D3D12DepthStencilDesc depth_stencil_state{};
        pso::D3D12IndexBufferStripCutValue ib_strip_cut_value = pso::D3D12IndexBufferStripCutValue::Disabled;
        pso::D3D12PrimitiveTopologyType primitive_topology_type = pso::D3D12PrimitiveTopologyType::Triangle;
        uint32_t num_render_targets = 0;
        pso::DxgiFormat rtv_formats[pso::kD3D12SimultaneousRenderTargetCount] = {};
        pso::DxgiFormat dsv_format = pso::DxgiFormat::UNKNOWN;
        pso::DxgiSampleDesc sample_desc{};

        bool operator==(const MeshDrawState& o) const noexcept;
    };
    struct MeshDrawStateHash {
        size_t operator()(const MeshDrawState& s) const noexcept;
    };
    using SharedMeshDrawState = std::shared_ptr<const MeshDrawState>;
    struct MeshDrawStateCache {
        mutable std::mutex mutex;
        std::unordered_map<MeshDrawState, std::weak_ptr<const MeshDrawState>, MeshDrawStateHash> entries;
    };

    static ViewKey make_view_key(const ViewRecord& record) noexcept;
    static SamplerKey make_sampler_key(const GpuCreateSampler2Payload& payload) noexcept;
    bool is_depth_resource(uint32_t resource_id) const;
    bool is_depth_texture_tracked(uint32_t resource_id) const;
    bool has_any_mip_offset_or_floor() const noexcept {
        return has_mip_offset_or_floor_.load(std::memory_order_acquire);
    }
    bool resolve_rtv_with_resource(uint64_t cpu_handle, pso::RenderTargetViewInfo* out,
                                   uint32_t* out_resource_id) const;
    bool resolve_dsv_with_resource(uint64_t cpu_handle, pso::DepthStencilViewInfo* out,
                                   uint32_t* out_resource_id) const;

    uint32_t intern_view(const ViewRecord& record, bool mark_depth_texture = false) const;
    std::vector<uint32_t> retire_views(uint32_t texture_id);
    void attach_bridge(CommandListBridge* bridge);
    void detach_bridge(CommandListBridge* bridge);
    void notify_bridges_invalidated(std::span<const uint32_t> resource_ids, std::span<const uint32_t> view_ids);
    // unregister_resources without the invalidation pass: appends what the pass must drop.
    void unregister_resources_quiet(std::span<const uint32_t> resource_ids,
                                    std::vector<uint32_t>* invalidated_resources,
                                    std::vector<uint32_t>* invalidated_views);
    size_t flush_deferred_destroys_impl(CommandEncoder& encoder, bool respect_unexecuted);

public:
    // O36 (tests): live interned views, sampler count, and device-shared bind group pool counts.
    size_t live_view_count() const;
    uint32_t test_intern_view(const ViewRecord& record) const { return intern_view(record); }
    size_t device_shared_bind_group_count() const;
    size_t warm_shared_bind_group_count() const;
    size_t cached_bind_group_plan_count() const;
    size_t cached_mesh_draw_state_count() const;
    ro_pack::PoolStats ro_pack_pool_stats() const;
    ro_pack_reuse::StoreStats ro_pack_reuse_stats() const;  // ro_pack_reuse.h: cached sets (#2419)
    st_spill::PoolStats st_spill_pool_stats() const;

    // Global guest-side bind-group budget across all command lists (#1077).
    gpu::BindGroupBudget& bind_group_budget() noexcept { return bind_group_budget_; }
    const gpu::BindGroupBudget& bind_group_budget() const noexcept { return bind_group_budget_; }
    gpu::BindGroupBudgetStats bind_group_budget_stats() const { return bind_group_budget_.stats(); }
    // Enforces the global cap across warm shared pools and all attached CommandListBridges.
    // Never evicts pinned/in-flight bind groups. Caller must NOT hold any bridge's cache_mutex_.
    // One pass at a time (#2419): a caller that finds a pass running returns 0 instead of queueing
    // behind it with stale candidates. A pass that leaves the budget over its cap backs off until
    // `headroom` more groups are live, unless `force` (present boundaries, where lists unpin).
    size_t enforce_bind_group_budget(CommandEncoder* immediate_encoder = nullptr, bool force = false);
    struct BindGroupEnforceStats {
        uint64_t passes = 0;           // passes that walked the bridges
        uint64_t skipped_busy = 0;     // another thread's pass was running
        uint64_t skipped_backoff = 0;  // the last pass made no progress and too few groups were added since
        uint64_t no_progress = 0;      // passes that ended still over the cap
    };
    BindGroupEnforceStats bind_group_enforce_stats() const noexcept {
        return {enforce_passes_.load(std::memory_order_relaxed), enforce_skipped_busy_.load(std::memory_order_relaxed),
                enforce_skipped_backoff_.load(std::memory_order_relaxed),
                enforce_no_progress_.load(std::memory_order_relaxed)};
    }

private:
    // Device-wide immutable shared bind group pool (active when share_bind_groups and
    // defer_device_object are both set). Creation packets go through defer_device_object so any
    // command list can safely bind a shared group in any execution order.
    bool is_device_shared_mode() const noexcept {
        return options_.share_bind_groups && static_cast<bool>(options_.defer_device_object);
    }
    uint64_t allocate_budget_owner_id() noexcept {
        return next_budget_owner_id_.fetch_add(1u, std::memory_order_relaxed);
    }
    uint32_t create_or_acquire_shared_bind_group(uint64_t content_hash, uint32_t layout_id, uint32_t flags,
                                                 std::span<const GpuBindGroupEntry2> entries, bool allow_warm,
                                                 bool* out_shared, CommandEncoder& fallback,
                                                 bool skip_budget_touch = false, bool* out_pinned = nullptr);
    bool release_shared_bind_group(uint32_t id, bool allow_warm_park, std::vector<uint32_t>* evicted_warm_ids,
                                   bool count_budget_evict = false);
    void release_shared_bind_groups_batch(std::span<const uint32_t> ids, bool count_budget_evict,
                                          std::vector<uint32_t>* last_ref_ids);
    size_t evict_warm_shared_bind_groups(size_t max_count, std::vector<uint32_t>* evicted_ids);
    size_t enforce_bind_group_budget_pass(size_t target_live, CommandEncoder* immediate_encoder);
    void invalidate_shared_bind_groups_for_resources(std::span<const uint32_t> resource_ids,
                                                     std::vector<uint32_t>* to_destroy);
    void erase_device_shared_group_locked(uint32_t id, bool was_evicted = false, bool defer_untrack = false);
    void compact_device_shared_links_locked();
    void compact_warm_shared_lru_locked();
    bool resolve_view_descriptor(uint64_t cpu_handle, d3d::DescriptorKind kind, d3d::ViewDescriptor* out) const;
    PipelineLayoutRecord* find_layout(uint64_t first_shader, uint64_t second_shader,
                                      bool* out_rect_list_expanded = nullptr);
    uint32_t module_id(uint64_t shader_identity, bool* known) const;
    // Emits the layout's creation packets the first time any list needs them.
    void ensure_layout_emitted(PipelineLayoutRecord* layout, CommandEncoder& encoder);
    void ensure_layout_emitted_impl(PipelineLayoutRecord* layout, CommandEncoder& encoder, bool by_prewarm);
    // Interns `desc` (sorts its bindings) into group / pipeline layout records; objects_mutex_ held. Null when refused.
    PipelineLayoutRecord* intern_pipeline_layout_locked(PipelineLayoutDesc& desc);
    // Title-side hand-off with the prewarm thread: waits for a build in progress (no-op without a prewarm warm list).
    void prewarm_barrier();
    // The title reached pipeline `pipeline_id` without creating it: when the prewarm built it, counts the
    // hit and enters it into the observed list. True when the prewarm built it with another layout than the
    // title's `layout` (a warm list recorded with another shader pack: the pipeline key does not name the
    // layout): the title's bind groups would not match it, so the caller creates the pipeline again with its
    // own layout; `graphics_key` (graphics pipelines) then receives the key the prewarm built it with.
    bool note_pipeline_reached(uint32_t pipeline_id, const PipelineLayoutRecord* layout,
                               pso::GraphicsPipelineKey* graphics_key = nullptr);
    // The title created a pipeline: describes it into the warm list.
    void record_graphics_pipeline(const pso::GraphicsPipelineKey& key, uint32_t vs_module, uint32_t fs_module,
                                  const PipelineLayoutRecord* layout);
    // A stage of a title pipeline has no pack key: counts it with what the module is (prewarm report).
    void note_stage_without_pack_key(uint32_t module);
    void record_compute_pipeline(const pso::ComputePipelineKey& key, uint32_t cs_module,
                                 const PipelineLayoutRecord* layout);
    bool describe_layout(const PipelineLayoutRecord* layout, PrewarmPipelineDesc* desc);
    // Returns the sampler id for `desc`, emitting CreateSampler2 on first use.
    uint32_t intern_sampler(const d3d::SamplerDesc& desc, CommandEncoder& encoder, uint64_t* diagnostics);
    // Root constant ring buffer id; emits its CreateBuffer on first use.
    uint32_t ensure_root_constant_ring(CommandEncoder& encoder); uint32_t ensure_sbuf_stride_pool(CommandEncoder& encoder); sbuf_stride::DevicePool& sbuf_stride_pool() noexcept { return sbuf_stride_pool_; }
    // Shared (0,0,0,1) vertex buffer for attributes no input element feeds (G62); created on first use.
    uint32_t ensure_default_vertex_buffer(CommandEncoder& encoder);
    // Reserves `bytes` (256-byte aligned start) in the ring and returns the offset; `lap` (optional)
    // receives the ring lap the offset belongs to (one per wrap; gpu/ring_span_guard.h).
    uint32_t allocate_root_constants(uint32_t bytes, bool* wrapped, uint64_t* lap = nullptr);
    // True exactly once per compute pipeline id: the caller emits CreateComputePipeline2.
    bool claim_compute_creation(uint32_t pipeline_id);

    // G66 ExecuteIndirect clamp pass: pipeline, group layout and output ring (created through
    // `encoder` on first use), its bind group over (args, count) buffers, and a ring window.
    struct IndirectClamp {
        uint32_t group_layout = 0;
        uint32_t pipeline = 0;
        uint32_t ring = 0;
        uint32_t stats = 0;  // indirect_split counters (binding 4)
    };
    // `pipeline` is the clamp pipeline of `kind` (params[5]); layout and ring are shared.
    IndirectClamp indirect_clamp(CommandEncoder& encoder, uint32_t kind = 0);
    uint32_t indirect_clamp_group(const IndirectClamp& clamp, uint32_t params_ring, uint32_t args, uint32_t count,
                                  CommandEncoder& encoder);
    // True when the (args, count) clamp bind group already exists (a batched clamp may use it).
    bool indirect_clamp_group_known(uint32_t args, uint32_t count);
    uint32_t allocate_indirect_window();
    // The root-constant pass (see indirect_constants_wgsl): pipeline and group layout created through
    // `encoder` on first use, and its bind group over (args, count) and a ring window size class.
    struct IndirectConstants {
        uint32_t group_layout = 0;
        uint32_t pipeline = 0;
    };
    IndirectConstants indirect_constants(CommandEncoder& encoder);
    // `window_bytes`: the (power of two) size of the ring window the dynamic offset selects.
    uint32_t indirect_constants_group(const IndirectConstants& pass, uint32_t ring, uint32_t args, uint32_t count,
                                      uint32_t window_bytes, CommandEncoder& encoder);

    // RT-class dispatch preparation (design sections 3 and 5): applies the gate, makes `ranges` (guest
    // address, size) resident, and emits through `encoder`, in this order: the arena / directory /
    // stats buffers on first use, the page uploads, the directory update, and the group's bind group
    // on first use. Returns the bind group for group 3, or 0 when the dispatch must be skipped
    // (counted per reason in the arena's counters).
    // With `sources` (the stage's address_sources, resolved through `inputs`) the order is: consume the
    // previous fault readback (pages the GPU missed become resident), plan from the sources, ensure,
    // then the uploads above; structures the CPU cannot walk skip the dispatch (structures_unavailable).
    uint32_t rt_prepare_dispatch(const GroupLayoutRecord& group, const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                                 CommandEncoder& encoder, const std::vector<rt_residency::AddressSource>* sources = nullptr,
                                 const rt_residency::DispatchInputs* inputs = nullptr,
                                 const ro_pack::Slice* ro_pack_slice = nullptr, const st_spill::Slice* st_spill_slice = nullptr,
                                 bool include_mesh_output = false, const dyn_heap::Bindings* dyn = nullptr,
                                 const ro_pack_direct::Bindings* ro_direct = nullptr);
    // Phase 1 ro_pack helper compute copy pipeline, bounded copy/group-3 bind group caches, and
    // bounded pooled mega-buffer slice allocator (#2419, #663).
    struct RoPackCopyPipeline {
        uint32_t group_layout = 0;
        uint32_t pipeline = 0;
    };
    RoPackCopyPipeline ro_pack_copy_pipeline(CommandEncoder& encoder);
    uint32_t ro_pack_copy_group(const RoPackCopyPipeline& pass, uint32_t params_ring, uint32_t src_buffer, uint32_t dst_buffer, CommandEncoder& encoder);
    RoPackCopyPipeline uav_clear_pipeline(CommandEncoder& encoder);
    uint32_t uav_clear_group(const RoPackCopyPipeline& pass, uint32_t params_ring, uint32_t dst_buffer, CommandEncoder& encoder);
    ro_pack::Slice ro_pack_allocate_slice(uint64_t required_bytes, CommandEncoder& encoder, bool* out_wrapped);
    bool ro_pack_reuse_place(const ro_pack::PackPlan& plan, CommandEncoder& encoder, ro_pack_reuse::Placement* out);
    // Unified runtime-owned group-3 bind group for any non-RT subset of {ms_out, ro_pack, st_spill, dyn_heap}.
    uint32_t runtime_group3_bind_group(const GroupLayoutRecord& group, const ro_pack::Slice* ro_slice,
                                       const st_spill::Slice* st_slice, CommandEncoder& encoder,
                                       const dyn_heap::Bindings* dyn = nullptr, bool include_mesh_output = false,
                                       const ro_pack_direct::Bindings* ro_direct = nullptr,
                                       RuntimeGroup3MruSlot* mru = nullptr);
    uint32_t ensure_mesh_output_buffer(CommandEncoder& encoder);
    dyn_heap::DeviceState& dyn_heap_state();
    void retire_dyn_heap_buffer(uint32_t buffer_id);  // drops group-3 BGs over buffer and defers destroy until unrecorded
    using SharedRoPackPlan = std::shared_ptr<const d3d::BindGroupPlan>;
    SharedRoPackPlan build_ro_pack_plan(const d3d::RootSignature& root_signature,
                                        const PipelineLayoutRecord* layout,
                                        uint32_t pipeline_stages);
    // Phase 2 st_spill dirty-clear & scatter compute pipelines, bounded caches, and pooled
    // spillover buffer slice allocator (@group(3) @binding(6), #2419, #663).
    struct StSpillPipeline {
        uint32_t group_layout = 0;
        uint32_t pipeline = 0;
    };
    StSpillPipeline st_spill_clear_pipeline(CommandEncoder& encoder);
    uint32_t st_spill_clear_group(const StSpillPipeline& pass, uint32_t params_ring, uint32_t spill_buffer,
                                  CommandEncoder& encoder);
    StSpillPipeline st_spill_scatter_pipeline(uint8_t dst_storage_format, uint8_t view_dimension,
                                              CommandEncoder& encoder);
    uint32_t st_spill_scatter_group(const StSpillPipeline& pass, uint32_t params_ring, uint32_t spill_buffer,
                                    uint32_t dst_texture, uint8_t dst_format, uint8_t view_dimension, uint32_t mip,
                                    uint32_t base_layer, CommandEncoder& encoder);
    st_spill::Slice st_spill_allocate_slice(uint64_t required_bytes, CommandEncoder& encoder, bool* out_wrapped);
    using SharedStSpillPlan = std::shared_ptr<const d3d::BindGroupPlan>;
    SharedStSpillPlan build_st_spill_plan(const d3d::RootSignature& root_signature,
                                          const PipelineLayoutRecord* layout,
                                          uint32_t pipeline_stages);
    // After an RT dispatch: when no fault readback is in flight, fills `payload` with a ReadbackBuffer of
    // the first words of pg6_rt_stats into device-owned staging (non-blocking; the next prepare consumes
    // it once the consumer's completion counter moved). False: nothing to issue.
    bool rt_fault_readback_begin(GpuReadbackBufferPayload* payload, uint32_t* stats_buffer_id);
    // G66 mesh pipelines: `base` (at most kMeshOutputGroup groups) padded with empty groups and
    // followed by the runtime-owned output group (binding 0, `visibility`, `binding_type`); null
    // when `base` has more groups.
    PipelineLayoutRecord* mesh_layout(PipelineLayoutRecord* base, uint32_t visibility, uint8_t binding_type);
    // The output buffer's bind group for runtime group layout `group` (created through `encoder` on first use).
    uint32_t mesh_output_group(const GroupLayoutRecord& group, CommandEncoder& encoder);
    // #2419 / #663: interns immutable BindGroupPlan vectors across PSOs via weak_ptr table.
    SharedBindGroupPlans intern_bind_group_plans(const d3d::RootSignature& root_signature,
                                                 const PipelineLayoutRecord* layout,
                                                 uint32_t pipeline_stages);
    SharedMeshDrawState intern_mesh_draw_state(const pso::D3D12GraphicsPsoDesc& sanitized_desc);
    // Lazily builds `state->stage_` and `state->draw_` on first mesh dispatch (thread-safe).
    void ensure_mesh_pipeline_materialized(MeshPipelineState* state);

    // #482 storage-format fallback: the intermediate texture of `resource_id` in `format` (same size,
    // dimension and mips), created through `encoder` on first use.
    // `mip`: the level the redirect stores to (the census counts the levels an intermediate is used at).
    uint32_t intermediate_storage_texture(uint32_t resource_id, const TextureInfo& info, uint8_t format,
                                          CommandEncoder& encoder, bool stencil_plane = false, uint32_t mip = 0);
    // The conversion pipeline writing `dst_format` views of `dimension` (GpuTextureViewDimension), and
    // its bind group for (src, dst, subresource); created through `encoder` on first use.
    struct StorageConversionPipeline {
        uint32_t group_layout = 0;
        uint32_t pipeline = 0;
    };
    StorageConversionPipeline storage_conversion_pipeline(uint8_t dst_format, uint8_t dimension,
                                                          CommandEncoder& encoder);
    uint32_t storage_conversion_group(const StorageConversionPipeline& pipeline, uint8_t dimension, uint32_t src,
                                      uint8_t src_format, uint32_t dst, uint8_t dst_format, uint32_t mip,
                                      uint32_t base_layer, uint32_t layer_count, CommandEncoder& encoder);
    // Fullscreen render-pass copy-out for renderable non-storage textures redirected through a
    // float/HDR intermediate (e.g. Rg11b10Ufloat/Rgb10a2Unorm/R16Float/Rg16Float/Bgra8Unorm when
    // texture-formats-tier1 / bgra8unorm-storage is unavailable).
    StorageConversionPipeline storage_render_out_pipeline(uint8_t target_format, CommandEncoder& encoder);
    uint32_t storage_render_out_group(uint32_t layout, uint32_t intermediate, uint8_t intermediate_format,
                                      uint32_t target_texture, uint32_t mip, uint32_t layer,
                                      CommandEncoder& encoder);
    // Drops the intermediates and conversion bind groups of `resource_id` (queued for frame-safe destroy)
    // and returns the retired intermediate texture ids so cached bind groups can be invalidated too.
    std::vector<uint32_t> retire_intermediates(uint32_t resource_id);
    std::vector<uint32_t> retire_intermediates(std::span<const uint32_t> resource_ids);  // one pass for all

    // Backlog 35: depth <-> colour twin copies. `twin_format` is the storage format (R32Float or
    // R32Uint), `depth_format` the depth texture's WebGPU format. The pipelines (a compute pass
    // sampling the depth aspect into the twin; a fullscreen draw writing frag_depth from it) and
    // their bind groups are created through `encoder` on first use.
    struct DepthTwinPipelines {
        uint32_t in_layout = 0;
        uint32_t in_pipeline = 0;
        uint32_t out_layout = 0;
        uint32_t out_pipeline = 0;
    };
    DepthTwinPipelines depth_twin_pipelines(uint8_t depth_format, uint8_t twin_format, CommandEncoder& encoder, DepthTwinEncoding encoding = static_cast<DepthTwinEncoding>(0));
    // Bind group of the compute copy (depth texture sampled, twin stored) or of the draw (twin read).
    uint32_t depth_twin_group(uint32_t layout, uint32_t depth_texture, uint32_t twin, bool into_twin,
                              uint8_t twin_format, uint32_t mip, uint32_t layer, CommandEncoder& encoder,
                              bool stencil_plane = false);
    // Backlog 35, stencil plane: an r32uint / r8uint twin holds the 8-bit stencil value. Copy in: a
    // compute pass sampling the stencil aspect into the twin. Copy out: the stencil plane is cleared
    // to 0 by the pass's load op, then eight masked draws (one per bit k: stencil op Replace, write
    // mask 1<<k, reference 1<<k, fragment discards where bit k of the twin is 0) set the bits.
    struct StencilTwinPipelines {
        uint32_t in_layout = 0;
        uint32_t in_pipeline = 0;
        uint32_t out_layout = 0;
        uint32_t out_pipeline[8] = {};
    };
    StencilTwinPipelines stencil_twin_pipelines(uint8_t depth_format, uint8_t twin_format, CommandEncoder& encoder);
    void flush_retired_locked(CommandEncoder& encoder);
    template <typename Fn>
    void emit_device_object(uint32_t id, CommandEncoder& fallback, Fn&& fn) {
        if (options_.defer_device_object && id != 0) {
            CommandEncoder create;
            fn(create);
            if (create.size() != 0) {
                options_.defer_device_object(id, create);
            }
        } else {
            fn(fallback);
        }
    }
    void erase_buffer_va_locked(uint64_t gpu_va, uint32_t resource_id);  // resources_mutex_ held

    d3d::DescriptorHeapRegistry& heaps_;
    BridgeOptions options_;
    const d3d::ResourceStateRegistry* resource_states_ = nullptr;
    std::unique_ptr<pso::PipelineCache> pipeline_cache_;

    mutable std::shared_mutex resources_mutex_;
    std::unordered_map<uint32_t, TextureInfo> textures_;
    // va -> (id, size) of every live buffer placed there, oldest first: placed buffers alias one heap
    // range, the newest owns the address, and retiring one leaves the others' entries.
    std::map<uint64_t, std::vector<std::pair<uint32_t, uint64_t>>> buffers_by_va_;
    std::unordered_map<uint32_t, uint64_t> buffer_va_;                  // id -> va
    std::unordered_map<uint32_t, uint64_t> buffer_allocated_;           // id -> WebGPU buffer size
    TextureVaIndex textures_by_va_;                                     // descriptor address -> live owners (oldest->newest)
    std::unordered_map<uint32_t, uint64_t> retired_resources_;  // id -> retired present; see retired()
    std::atomic<uint64_t> retire_epoch_{0};
    storage_home_reloc::Pool storage_home_reloc_;
    atomic_image_redirect::Cache atomic_image_cache_;
    std::atomic<uint64_t> residency_epoch_{0};
    std::atomic<bool> has_mip_offset_or_floor_{false};
    std::unordered_map<uint64_t, uint32_t> shader_modules_;
    std::unordered_map<uint64_t, MeshDrawVsSpec> mesh_draw_vs_specs_;  // runtime mesh-draw vertex stages (prewarm v5)

    mutable std::mutex views_mutex_;
    mutable std::deque<ViewRecord> views_;  // index = view_id - 1 (stable addresses)
    mutable std::unordered_map<ViewKey, uint32_t, ViewKeyHash> view_ids_;
    // O36/G81: views die with their texture: the id is recycled (free list) and the interned key dropped.
    mutable std::deque<uint8_t> view_live_;                                   // index = view_id - 1; 0 = free
    mutable std::unordered_map<uint32_t, std::vector<uint32_t>, SplitMix32Hash> views_by_texture_;
    mutable std::unordered_set<uint32_t, SplitMix32Hash> depth_textures_;     // typeless/depth resources used as DSV
    mutable std::atomic<size_t> depth_textures_count_{0};
    mutable std::vector<uint32_t> free_views_;
    mutable size_t views_tracked_ = 0;     // under views_mutex_: this device's share of the live-view gauge
    size_t samplers_tracked_ = 0;          // under objects_mutex_: its share of the sampler gauge

    mutable std::mutex objects_mutex_;  // layouts, samplers, root constant ring
    std::vector<std::unique_ptr<GroupLayoutRecord>> group_layouts_;
    std::unordered_map<uint64_t, std::vector<GroupLayoutRecord*>, SplitMix64Hash> group_layouts_by_hash_;
    std::vector<std::unique_ptr<PipelineLayoutRecord>> pipeline_layouts_;
    std::unordered_map<uint64_t, std::vector<PipelineLayoutRecord*>, SplitMix64Hash> pipeline_layouts_by_hash_;
    struct ShaderLayoutEntry {
        PipelineLayoutRecord* layout = nullptr;
        bool rect_list_expanded = false;
    };
    std::unordered_map<ShaderPairKey, ShaderLayoutEntry, ShaderPairKeyHash> layouts_by_shaders_;
    std::unordered_map<SamplerKey, uint32_t, SamplerKeyHash> samplers_;
    std::unordered_set<uint32_t, SplitMix32Hash> emitted_compute_;
    // Pipeline prewarm hand-off. Lock order: prewarm_mutex_, then objects_mutex_.
    std::function<uint64_t(uint32_t)> module_pack_key_;
    // BridgeOptions::slot_trace_keys: draws traced per (pack key, present window).
    std::mutex slot_trace_mutex_;
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> slot_trace_taken_;
    std::atomic<bool> prewarm_sync_{false};
    std::mutex prewarm_mutex_;
    struct PrewarmBuilt {
        uint32_t task = 0;
        const PipelineLayoutRecord* layout = nullptr;  // the layout the prewarm created it with
        pso::GraphicsPipelineKey graphics{};
    };
    std::unordered_map<uint32_t, PrewarmBuilt> prewarm_pipelines_;  // pipeline id -> its prewarm build, until the title reaches it
    uint32_t ring_buffer_id_ = 0; uint32_t sbuf_stride_pool_id_ = 0;
    std::atomic<uint32_t> ring_buffer_id_cached_{0}; std::atomic<uint32_t> sbuf_stride_pool_id_cached_{0}; sbuf_stride::DevicePool sbuf_stride_pool_;
    uint32_t default_vertex_buffer_id_ = 0;
    std::atomic<uint32_t> default_vertex_buffer_id_cached_{0};
    AtomicRingCursor ring_cursor_;
    struct IntermediateUse {
        uint32_t mips = 0;          // levels a redirect stored to (bit per level)
        uint32_t idle_samples = 0;  // census samples since it was last used (age_intermediates)
        bool used = false;          // used since the last census sample
    };
    std::unordered_map<uint32_t, IntermediateUse> intermediate_use_;  // intermediate id -> its use
    std::unordered_map<IntermediateKey, uint32_t, IntermediateKeyHash> intermediates_;  // (texture, format) -> texture
    std::unordered_map<uint32_t, StencilTwinPipelines, SplitMix32Hash> stencil_twin_pipelines_;  // depth format << 8 | twin format
    std::unordered_map<uint32_t, DepthTwinPipelines, SplitMix32Hash> depth_twin_pipelines_;  // depth format << 8 | twin format
    std::unordered_map<uint32_t, StorageConversionPipeline, SplitMix32Hash> conversion_pipelines_;  // dst format << 8 | dimension
    std::unordered_map<uint32_t, StorageConversionPipeline, SplitMix32Hash> render_out_pipelines_;  // target format -> render copy-out
    std::unordered_map<ConversionGroupKey, BoundedGroupEntry, ConversionGroupKeyHash> conversion_groups_;  // (layout, src, dst, mip, layers)
    std::deque<std::pair<uint64_t, ConversionGroupKey>> conversion_group_lru_;
    uint64_t conversion_group_tick_ = 0;
    std::vector<uint32_t> retired_ids_;                                   // DestroyResource at next safe point
    IndirectClamp indirect_clamp_{};
    uint32_t indirect_clamp_pipelines_[kIndirectClampKinds] = {};
    IndirectConstants indirect_constants_{};
    std::unordered_map<IndirectConstantsKey, BoundedGroupEntry, IndirectConstantsKeyHash> indirect_constants_groups_;
    std::deque<std::pair<uint64_t, IndirectConstantsKey>> indirect_constants_lru_;
    uint64_t indirect_constants_tick_ = 0;
    std::unordered_map<ResourcePairKey, BoundedGroupEntry, ResourcePairKeyHash> indirect_groups_;  // (args, count) -> bind group
    std::deque<std::pair<uint64_t, ResourcePairKey>> indirect_group_lru_;
    uint64_t indirect_group_tick_ = 0;
    uint32_t indirect_cursor_ = 0;
    std::unordered_map<MeshLayoutKey, PipelineLayoutRecord*, MeshLayoutKeyHash> mesh_layouts_;
    GroupLayoutRecord* empty_group_layout_ = nullptr;
    GroupLayoutRecord* rt_group_layout_ = nullptr;  // the runtime-owned RT arena group (bindings 16-21)
    std::unordered_map<RuntimeGroup3Key, GroupLayoutRecord*, RuntimeGroup3KeyHash> runtime_group3_layouts_;
    RoPackCopyPipeline ro_pack_copy_{};
    std::unordered_map<ResourcePairKey, BoundedGroupEntry, ResourcePairKeyHash> ro_pack_copy_groups_;
    std::deque<std::pair<uint64_t, ResourcePairKey>> ro_pack_copy_group_lru_;
    uint64_t ro_pack_copy_group_tick_ = 0;
    RuntimeGroup3Cache runtime_group3_cache_{ro_pack::kMaxGroup3BindGroups};
    ro_pack::MegaBufferPool ro_pack_pool_;
    ro_pack_reuse::Store ro_reuse_store_;  // under objects_mutex_
    std::atomic<uint64_t> ro_reuse_present_{0};  // synced_present_count_ for the Store (no retire lock)
    std::unique_ptr<dyn_heap::DeviceState> dyn_heap_;  // created on the first dyn_heap dispatch or upload
    std::atomic<dyn_heap::DeviceState*> dyn_heap_ptr_{nullptr};  // dyn_heap_.get(), read without objects_mutex_
    std::unique_ptr<uav_clear::DeviceState> uav_clear_;  // GPU ClearUnorderedAccessView state (#2419)
    StSpillPipeline st_spill_clear_{};
    std::unordered_map<uint32_t, BoundedGroupEntry, SplitMix32Hash> st_spill_clear_groups_;
    std::deque<std::pair<uint64_t, uint32_t>> st_spill_clear_group_lru_;
    uint64_t st_spill_clear_group_tick_ = 0;
    std::unordered_map<uint32_t, StSpillPipeline, SplitMix32Hash> st_spill_scatter_pipelines_;
    std::unordered_map<StSpillScatterGroupKey, BoundedGroupEntry, StSpillScatterGroupKeyHash> st_spill_scatter_groups_;
    std::deque<std::pair<uint64_t, StSpillScatterGroupKey>> st_spill_scatter_group_lru_;
    uint64_t st_spill_scatter_group_tick_ = 0;
    st_spill::SpillBufferPool st_spill_pool_;
    uint32_t mesh_output_buffer_ = 0;
    std::atomic<uint32_t> mesh_output_buffer_cached_{0};
    std::unordered_map<uint32_t, uint32_t, SplitMix32Hash> mesh_output_groups_;  // runtime group layout id -> bind group
    // RT arena (created lazily by the first RT-class dispatch).
    std::unique_ptr<rt_arena::Arena> rt_arena_;
    uint32_t rt_buffers_[rt_arena::kArenaCount] = {};
    uint32_t rt_dir_buffer_ = 0, rt_stats_buffer_ = 0;
    // Fault readback (rt_residency::FaultTracker): staging the consumer writes, its completion counter.
    rt_residency::FaultTracker rt_faults_;
    std::unique_ptr<uint32_t[]> rt_fault_words_;
    std::atomic<uint32_t> rt_fault_done_{0};
    uint32_t rt_fault_issued_ = 0;
    uint32_t rt_fault_consumed_ = 0;
    bool rt_fault_zero_pending_ = false;
    uint64_t rt_plans_ = 0, rt_unresolved_ = 0, rt_structures_ = 0, rt_bad_headers_ = 0;
    uint64_t rt_tables_followed_ = 0, rt_table_buffers_ = 0;
    uint64_t rt_table_skips_[static_cast<size_t>(rt_residency::TableSkip::Count)] = {};
    uint64_t rt_unresolved_by_reason_[static_cast<size_t>(rt_residency::Unresolved::Count)] = {};
    std::unordered_map<uint32_t, uint32_t, SplitMix32Hash> rt_groups_;  // runtime group layout id -> bind group

    mutable std::mutex bridges_mutex_;
    std::vector<CommandListBridge*> bridges_;
    // Per resource id: the unexecuted bridges whose recorded_resources_ hold it (kept by the bridges
    // under their recorded_mutex_; see RecordedResourceCounts).
    RecordedResourceCounts recorded_counts_;

    // Device-wide shared bind group registry + bounded warm LRU (leaf lock: never acquires
    // bridges_mutex_, cache_mutex_, objects_mutex_, or retire_mutex_).
    struct DeviceSharedBindGroup {
        uint64_t hash = 0;
        uint32_t refs = 0;
        uint32_t layout_id = 0;
        uint32_t flags = 0;
        bool allow_warm = true;
        bool retired = false;
        bool in_warm = false;
        uint64_t warm_tick = 0;
        std::vector<GpuBindGroupEntry2> entries;
        std::vector<uint32_t> resource_ids;
    };
    mutable std::mutex shared_bg_mutex_;
    std::unordered_map<uint32_t, DeviceSharedBindGroup> device_shared_groups_;
    std::unordered_map<uint64_t, uint32_t> device_shared_by_content_;
    std::unordered_map<uint32_t, std::vector<uint32_t>> device_shared_by_resource_;
    std::deque<std::pair<uint64_t, uint32_t>> warm_shared_lru_;
    size_t warm_shared_count_ = 0;
    uint64_t warm_shared_tick_ = 0;
    size_t stale_shared_resource_links_ = 0;

    mutable std::mutex retire_mutex_;
    std::unordered_set<uint32_t> frame_used_resources_;
    std::unordered_map<uint32_t, uint64_t> resource_last_use_;
    uint64_t resource_use_tick_ = 0;
    std::vector<uint32_t> deferred_destroys_;
    std::unordered_set<uint32_t> deferred_destroy_set_;
    std::vector<std::pair<uint32_t, uint64_t>> unrecorded_destroys_;  // {id, deferred_flushes_ when queued}
    std::atomic<uint64_t> deferred_flushes_{0};
    uint64_t synced_present_count_ = 0;
    mutable prune::DevicePruneState prune_state_;

    gpu::BindGroupBudget bind_group_budget_;
    std::atomic<uint64_t> next_budget_owner_id_{1};
    // enforce_bind_group_budget: single-flight lock (taken before bridges_mutex_, never while holding
    // it) and the live count below which a pass that made no progress is not retried (0: no backoff).
    std::mutex enforce_mutex_;
    std::atomic<size_t> enforce_retry_live_{0};
    std::atomic<uint64_t> enforce_passes_{0};
    std::atomic<uint64_t> enforce_skipped_busy_{0};
    std::atomic<uint64_t> enforce_skipped_backoff_{0};
    std::atomic<uint64_t> enforce_no_progress_{0};

    std::shared_ptr<BindGroupPlanCache> plan_cache_ = std::make_shared<BindGroupPlanCache>();
    std::shared_ptr<MeshDrawStateCache> mesh_draw_state_cache_ = std::make_shared<MeshDrawStateCache>();
    std::mutex mesh_materialize_mutex_;
    uav_draw_target::Cache uav_draw_targets_;
};

// Graphics PSO as seen by the bridge: the G7 GraphicsPso plus everything needed to emit its packets.
class GraphicsPipelineState {
public:
    pso::GraphicsPso& pso() noexcept { return pso_; }
    const d3d::RootSignature* root_signature() const noexcept { return root_signature_; }
    uint64_t diagnostics() const noexcept { return diagnostics_; }
    const std::vector<d3d::BindGroupPlan>* bind_group_plans() const noexcept { return plans_.get(); }
    bool rect_list_expanded() const noexcept { return rect_list_expanded_; }

private:
    friend class StateBridgeDevice;
    friend class CommandListBridge;
    GraphicsPipelineState(const pso::D3D12GraphicsPsoDesc& desc, const pso::PipelineKeyOptions& options)
        : pso_(desc, options) {}

    pso::GraphicsPso pso_;
    const d3d::RootSignature* root_signature_ = nullptr;
    uint32_t vs_module_id_ = 0;
    uint32_t fs_module_id_ = 0;
    StateBridgeDevice::PipelineLayoutRecord* layout_ = nullptr;
    StateBridgeDevice::SharedBindGroupPlans plans_;  // one per layout group (shared across PSOs)
    StateBridgeDevice::SharedRoPackPlan ro_pack_plan_;
    uint64_t diagnostics_ = 0;                       // BridgeDiag bits found at creation
    bool rect_list_expanded_ = false;                // VS wraps 3-vertex RECTLIST rects into 6 vertices (#663)
    eager_pso::Mark eager_;                          // pipeline created at PSO creation (eager_pso.h)
};

class ComputePipelineState {
public:
    uint32_t pipeline_id() const noexcept { return pipeline_id_; }
    const d3d::RootSignature* root_signature() const noexcept { return root_signature_; }
    uint64_t diagnostics() const noexcept { return diagnostics_; }
    const std::vector<d3d::BindGroupPlan>* bind_group_plans() const noexcept { return plans_.get(); }

private:
    friend class StateBridgeDevice;
    friend class CommandListBridge;
    ComputePipelineState() = default;

    pso::ComputePipelineKey key_{};
    uint32_t pipeline_id_ = 0;
    const d3d::RootSignature* root_signature_ = nullptr;
    uint32_t cs_module_id_ = 0;
    StateBridgeDevice::PipelineLayoutRecord* layout_ = nullptr;
    StateBridgeDevice::SharedBindGroupPlans plans_;  // one per layout group (shared across PSOs)
    StateBridgeDevice::SharedRoPackPlan ro_pack_plan_;
    StateBridgeDevice::SharedStSpillPlan st_spill_plan_;
    uint64_t diagnostics_ = 0;
    eager_pso::Mark eager_;
};

// G66: a mesh pipeline state (see MeshOutputLayout).
// Internal compute/graphics sub-objects (`stage_` and `draw_`) are materialized lazily on first
// mesh dispatch so never-drawn mesh PSOs avoid eager GraphicsPso/ComputePipelineState and
// BindGroupPlan allocations.
class MeshPipelineState {
public:
    GraphicsPipelineState* draw() const noexcept {
        return materialized_.load(std::memory_order_acquire) ? draw_.get() : nullptr;
    }
    ComputePipelineState* stage() const noexcept {
        return materialized_.load(std::memory_order_acquire) ? stage_.get() : nullptr;
    }
    bool materialized() const noexcept { return materialized_.load(std::memory_order_acquire); }
    const MeshOutputLayout& output() const noexcept { return output_; }
    uint64_t diagnostics() const noexcept { return diagnostics_; }

private:
    friend class StateBridgeDevice;
    friend class CommandListBridge;
    std::unique_ptr<GraphicsPipelineState> draw_;
    std::unique_ptr<ComputePipelineState> stage_;
    StateBridgeDevice::SharedMeshDrawState draw_state_;
    const d3d::RootSignature* root_signature_ = nullptr;
    StateBridgeDevice::PipelineLayoutRecord* stage_base_layout_ = nullptr;
    StateBridgeDevice::PipelineLayoutRecord* draw_base_layout_ = nullptr;
    uint64_t mesh_shader_ = 0;
    uint64_t draw_vs_ = 0;
    uint64_t draw_ps_ = 0;
    uint64_t stage_diagnostics_ = 0;
    uint64_t draw_diagnostics_ = 0;
    uint64_t diagnostics_ = 0;
    uint32_t root_signature_id_ = 0;
    uint32_t stage_cs_module_id_ = 0;
    uint32_t draw_vs_module_id_ = 0;
    uint32_t draw_fs_module_id_ = 0;
    MeshOutputLayout output_{};
    std::atomic<bool> materialized_{false};
};

// =====================================================================================================
// Per-command-list recording API (ID3D12GraphicsCommandList subset)
// =====================================================================================================

struct BridgeStats {
    uint64_t draws = 0;
    uint64_t draws_skipped = 0;
    uint64_t null_bound_unresolved = 0;  // draws/dispatches with a plan-unresolved binding bound null
    uint64_t null_bound_empty = 0;       // draws/dispatches with an empty-slot (null descriptor) binding bound null
    uint64_t dispatches = 0, render_passes = 0, empty_passes_elided = 0; // empty passes turned into Nops
    uint64_t pipelines_created = 0;
    uint64_t bind_groups_created = 0;
    uint64_t bind_groups_retired = 0;
    uint64_t bind_groups_invalidated = 0;       // G70: cached bind groups evicted on resource/view unregister
    uint64_t bind_groups_relocation_moved = 0;  // G66: cache hits re-created, a relocated home moved
    uint64_t bind_groups_resource_retired = 0;  // G66: cache hits re-built, a bound resource was destroyed
    uint64_t retired_resources_nulled = 0;      // G66: bindings of destroyed textures/buffers bound null
    uint64_t bind_group_cache_hits = 0;    // G66: bind group lookups answered without a CreateBindGroup
    uint64_t bind_group_cache_misses = 0;  // ... rebuilt (first use or changed descriptors)
    uint64_t memory_bind_groups = 0;            // bind groups over descriptor memory (recorded)
    uint64_t memory_bind_groups_refreshed = 0;  // ... rebuilt at ExecuteCommandLists (words changed)
    uint64_t memory_refresh_retire_scans = 0, texture_sync_dedup_hits = 0;  // R6 #5b, #5d
    // #663: why bind groups are created. Cache misses by what moved since the previous lookup of the
    // same group layout (d3d::BindGroupCache::MissReasons, in the same order), empty groups, and the
    // CreateBindGroup2 packets refresh_memory_bind_groups emits for groups an earlier recording made.
    uint64_t bg_miss_first = 0;
    uint64_t bg_miss_plan = 0;
    uint64_t bg_miss_table = 0;
    uint64_t bg_miss_root_view = 0;
    uint64_t bg_miss_heap_index = 0;
    uint64_t bg_miss_only_table = 0;
    uint64_t bg_miss_only_root_view = 0;
    uint64_t bg_miss_content = 0;
    uint64_t bind_groups_empty_created = 0;
    uint64_t bind_groups_refresh_created = 0;
    // Created groups whose entries equal the previous group created for the same layout by this
    // list, and those that differ from it only in buffer offsets (all of them root-view entries:
    // `_root`).
    uint64_t bind_groups_same_as_prev = 0;
    uint64_t bind_groups_offsets_only = 0;
    uint64_t bind_groups_offsets_only_root = 0;
    uint64_t bind_groups_memory_created = 0;  // created groups over descriptor memory (refreshed at execution)
    // Cache misses bound to a live group with the same GPU content instead of a new one (not counted
    // in bind_groups_created; BridgeOptions::share_bind_groups).
    uint64_t bind_groups_shared = 0;
    // ... of them over descriptor memory whose words changed for one entry by execution: re-created
    // for that entry under a new id (also counted in bind_groups_refresh_created).
    uint64_t bind_groups_refresh_split = 0, bind_groups_refresh_dyn_patched = 0;
    uint64_t root_constant_uploads = 0;
    uint64_t clear_fallbacks_dropped = 0;
    uint64_t usage_conflicts = 0;
    uint64_t texture_memory_syncs = 0;
    // Uniform bindings smaller than the stage's block with no room in their buffer, bound as a
    // relocated copy zero-extended to the block size.
    uint64_t uniforms_zero_extended = 0;
    // Read-only storage bindings at an offset not a multiple of 256, bound as a relocated copy (O36).
    uint64_t storage_relocated = 0;
    // #2419: writable bindings of a storage relocation home copied back to their real range after a
    // dispatch (and in before it), the bytes, and those that could not be (no range, misaligned).
    uint64_t home_writebacks = 0;
    uint64_t home_writeback_bytes = 0;
    uint64_t home_writeback_skipped = 0;
    // Helper dispatches in a stage's compute pass after which the stage's bind groups had to be looked
    // up again (a bound record was dropped meanwhile; rebind_compute_stage).
    uint64_t compute_groups_rebuilt = 0;
    // Storage-texture bindings of a texture created without STORAGE_BINDING usage, bound as null
    // (a storage view of it would invalidate the bind group and the whole command buffer).
    uint64_t storage_views_without_usage = 0;
    // ... of a texture whose format is not the stage's storage format, bound as null too.
    uint64_t storage_views_format_mismatch = 0;
    // Redirected storage views whose texture is also a render attachment of the draw's pass: counted, not converted.
    uint64_t storage_views_attachment_alias = 0;
    // Compute storage-texture bindings of another format than the stage's bound instead to an
    // intermediate texture in the stage's format (#482: both formats storage-capable and float),
    // converted into the real texture after the dispatch (and from it before, for read access).
    uint64_t storage_views_converted = 0;
    // Conversion dispatches emitted for them (intermediate <-> real texture).
    uint64_t storage_conversions = 0;
    // Storage-texture bindings of a depth/stencil-format texture that could NOT be given a twin
    // (backlog 35): bound null because WebGPU has no storage access on depth formats, so their
    // writes are lost. Counted here, never faked. A twin needs a compute-only 2D binding of the
    // depth aspect in the storage format r32float or r32uint, or of the stencil aspect of a
    // depth-stencil format in r32uint or r8uint (stencil twin).
    uint64_t storage_views_depth_untwinned = 0;
    // Backlog 35: storage-texture bindings of a depth texture bound to a colour-format twin
    // instead, the depth -> twin copies (compute) and twin -> depth copies (a fullscreen draw
    // writing frag_depth) emitted for them. Copies in are skipped while the twin is known equal.
    uint64_t depth_twin_bindings = 0;
    uint64_t depth_twin_copies_in = 0;
    uint64_t depth_twin_copies_out = 0;
    // Backlog 35, stencil plane: bindings of the stencil aspect bound to an r32uint / r8uint twin,
    // the stencil -> twin copies (compute) and twin -> stencil write-backs (a clear plus eight
    // masked draws each) emitted for them, and the masked draws themselves.
    uint64_t stencil_twin_bindings = 0;
    uint64_t stencil_twin_copies_in = 0;
    uint64_t stencil_twin_copies_out = 0;
    uint64_t stencil_twin_draws = 0;
    // Dispatches (direct and indirect) dropped because a writable storage binding is null: reads
    // would give zero and atomics no progress, so work-queue / spin-wait loops can hang the device
    // (backlog 39). Their other writes are lost. Counted per dispatch; the distinct pipelines hit
    // are in null_storage_dispatch_pipelines (each logged once through diagnostics).
    uint64_t dispatches_dropped_null_storage = 0;
    uint64_t null_storage_dispatch_pipelines = 0;
    // Heap-indexed bindings (SM 6.6 directly indexed heaps) whose root-constant index fell outside
    // the bound heap: bound as null.
    uint64_t heap_index_misses = 0;
    // ... of those, CB-indexed bindings (G62) whose index could not be read from the constant buffer.
    uint64_t cb_index_misses = 0;
    // G66 ExecuteIndirect: executions emitted, the indirect draws/dispatches they emitted, executions
    // skipped (invalid arguments, no pipeline, storage redirects), and commands dropped over
    // kMaxIndirectCommands.
    uint64_t indirect_executions = 0;
    uint64_t indirect_commands = 0;
    uint64_t indirect_skipped = 0;
    uint64_t indirect_truncated = 0;
    uint64_t indirect_clamps_batched = 0;  // clamps recorded ahead of their draws (backlog 41)
    // ExecuteIndirect with root-constant arguments: executions and commands emitted through the
    // GPU-side constants pass (their values are never read back), commands cut by the chunk size.
    uint64_t indirect_constant_executions = 0;
    uint64_t indirect_constant_commands = 0;
    // G66 mesh pipelines: mesh dispatches emitted (direct, and indirect commands), and mesh work
    // skipped (no mesh pipeline state bound, invalid group counts, bindings that cannot be built).
    uint64_t mesh_dispatches = 0;
    uint64_t mesh_skipped = 0;
    // RT-class compute dispatches recorded / skipped (reasons in the device's rt_arena counters).
    uint64_t rt_dispatches = 0;
    uint64_t rt_skipped = 0;
    // Phase 1 ro_pack mega-packing (@group(3) @binding(5), #2419, #663).
    uint64_t ro_pack_dispatches = 0;
    uint64_t ro_pack_copies = 0;
    uint64_t ro_pack_zero_entries = 0;
    uint64_t ro_pack_pool_wraps = 0;
    // Phase 2 st_spill write-only storage-texture spillover (@group(3) @binding(6), #2419, #663).
    uint64_t st_spill_dispatches = 0;
    uint64_t st_spill_scatters = 0;
    uint64_t st_spill_render_outs = 0;
    uint64_t st_spill_zero_entries = 0;
    uint64_t st_spill_pool_wraps = 0;
    // G66 partly-held mip chains: sampled texture bindings emitted with their base mip level raised
    // to the texture's first held level or the view's min-LOD clamp, and cached bind groups
    // re-created because a bound texture's held levels changed.
    uint64_t mip_clamped_binds = 0;
    uint64_t bind_groups_residency_changed = 0;
};

class CommandListBridge {
public:
    CommandListBridge(StateBridgeDevice& device, CommandEncoder& encoder);
    ~CommandListBridge();
    CommandListBridge(const CommandListBridge&) = delete;
    CommandListBridge& operator=(const CommandListBridge&) = delete;

    // ID3D12GraphicsCommandList::Reset (state back to defaults; the encoder is not cleared).
    void Reset(GraphicsPipelineState* initial_state = nullptr);
    // Flushes pending clears, ends the open render pass and finishes the list.
    void Close();
    // Emits Present into the encoder and flushes end-of-frame deferred DestroyResource packets after it.
    void Present();
    // Drains any pending resource/view invalidations queued by StateBridgeDevice::unregister_resource.
    void flush_invalidations();
    size_t cached_bind_group_count() const;
    bool is_open() const noexcept { return open_; }

    // RT-class compute pipelines (layout with the arena group): guest address ranges (addr, size) the
    // next dispatch's trace programs read, made resident before it. Cleared by every RT dispatch (run
    // or skipped) and by Reset.
    void RtRequireRange(uint64_t addr, uint64_t size);

    // Pipeline state.
    void SetPipelineState(GraphicsPipelineState* pso);
    void SetComputePipelineState(ComputePipelineState* pso);
    // G66: binds a mesh pipeline state (graphics slot); SetPipelineState unbinds it.
    void SetMeshPipelineState(MeshPipelineState* pso);

    // Output merger / clears.
    void OMSetRenderTargets(uint32_t num_render_target_descriptors,
                            const d3d::CpuDescriptorHandle* render_target_descriptors,
                            bool rts_single_handle_to_descriptor_range,
                            const d3d::CpuDescriptorHandle* depth_stencil_descriptor);
    void ClearRenderTargetView(d3d::CpuDescriptorHandle rtv,
                               const float color_rgba[4],
                               uint32_t num_rects = 0,
                               const pso::D3D12Rect* rects = nullptr);
    void ClearDepthStencilView(d3d::CpuDescriptorHandle dsv,
                               uint32_t clear_flags,
                               float depth,
                               uint8_t stencil,
                               uint32_t num_rects = 0,
                               const pso::D3D12Rect* rects = nullptr);
    void OMSetBlendFactor(const float blend_factor[4]);
    void OMSetStencilRef(uint32_t stencil_ref);

    // Rasterizer.
    void RSSetViewports(uint32_t num_viewports, const pso::D3D12Viewport* viewports);
    void RSSetScissorRects(uint32_t num_rects, const pso::D3D12Rect* rects);

    // Input assembler.
    void IASetPrimitiveTopology(pso::D3DPrimitiveTopology topology);
    void IASetVertexBuffers(uint32_t start_slot, uint32_t num_views, const d3d12_xs::D3D12VertexBufferView* views);
    void IASetIndexBuffer(const d3d12_xs::D3D12IndexBufferView* view);

    // Root signature and arguments.
    d3d::Status SetDescriptorHeaps(uint32_t count, d3d::DescriptorHeap* const* heaps);
    d3d::Status SetGraphicsRootSignature(const d3d::RootSignature* signature);
    d3d::Status SetComputeRootSignature(const d3d::RootSignature* signature);
    d3d::Status SetGraphicsRootDescriptorTable(uint32_t parameter_index, d3d::GpuDescriptorHandle base);
    d3d::Status SetComputeRootDescriptorTable(uint32_t parameter_index, d3d::GpuDescriptorHandle base);
    d3d::Status SetGraphicsRoot32BitConstants(uint32_t parameter_index, uint32_t num_values, const uint32_t* values, uint32_t dest_offset);
    d3d::Status SetComputeRoot32BitConstants(uint32_t parameter_index, uint32_t num_values, const uint32_t* values, uint32_t dest_offset);
    d3d::Status SetGraphicsRootConstantBufferView(uint32_t parameter_index, uint64_t gpu_address);
    d3d::Status SetComputeRootConstantBufferView(uint32_t parameter_index, uint64_t gpu_address);
    d3d::Status SetGraphicsRootShaderResourceView(uint32_t parameter_index, uint64_t gpu_address);
    d3d::Status SetComputeRootShaderResourceView(uint32_t parameter_index, uint64_t gpu_address);
    d3d::Status SetGraphicsRootUnorderedAccessView(uint32_t parameter_index, uint64_t gpu_address);
    d3d::Status SetComputeRootUnorderedAccessView(uint32_t parameter_index, uint64_t gpu_address);

    // Work.
    void DrawInstanced(uint32_t vertex_count_per_instance, uint32_t instance_count,
                       uint32_t start_vertex_location, uint32_t start_instance_location);
    void DrawIndexedInstanced(uint32_t index_count_per_instance, uint32_t instance_count,
                              uint32_t start_index_location, int32_t base_vertex_location,
                              uint32_t start_instance_location);
    void Dispatch(uint32_t thread_group_count_x, uint32_t thread_group_count_y, uint32_t thread_group_count_z);
    // G66: ExecuteIndirect (see IndirectExecution). False when skipped (counted in stats().indirect_skipped;
    // the reason in last_indirect_skip()).
    bool ExecuteIndirect(const IndirectExecution& execution);
    IndirectSkipReason last_indirect_skip() const noexcept { return last_indirect_skip_; }
    // G66: DispatchMesh with the bound mesh pipeline state: x * y * z groups, each dimension at most
    // kMaxIndirectWorkgroups and x * y * z at most mesh_max_groups. A zero dimension is no work (true,
    // no packets). False when skipped (counted in stats().mesh_skipped).
    bool DispatchMesh(uint32_t thread_group_count_x, uint32_t thread_group_count_y, uint32_t thread_group_count_z);

    // Barriers: flush pending clears and end the render pass (WebGPU usage scopes), then track states.
    void ResourceBarrier(uint32_t num_barriers, const d3d::ResourceBarrier* barriers);

    // Textures a recorded compute dispatch writes through a writable storage view (backlog 8): the
    // resource id and the first mip of the view. take_written_textures moves them out (deduplicated,
    // in first-written order) and clears the list.
    struct WrittenTexture {
        uint32_t resource_id = 0;
        uint32_t mip = 0;
        bool operator==(const WrittenTexture& o) const { return resource_id == o.resource_id && mip == o.mip; }
    };
    void take_written_textures(std::vector<WrittenTexture>* out) {
        out->insert(out->end(), dispatch_written_.begin(), dispatch_written_.end());
        dispatch_written_.clear();
    }

    // G66 read-back: ends the open render pass (pending clears first) and emits ReadbackBuffer / ReadbackTexture.
    size_t Readback(GpuOpcode opcode, const void* payload, uint32_t payload_bytes, uint32_t resource_id, uint16_t packet_flags = 0);
    // Query packets (kGpuOpcodeQuery / kGpuOpcodeResolveQuery); `ends_pass` ends any open render pass first.
    void QueryPacket(GpuOpcode opcode, const void* payload, uint32_t payload_bytes, uint32_t resource_id, bool ends_pass);
    // GPU-ordered compute copy & UAV buffer clear passes (#2419).
    bool CopyBuffer(uint32_t dst_id, uint64_t dst_offset, uint32_t src_id, uint64_t src_offset, uint64_t bytes);
    bool ClearBuffer(uint32_t dst_id, uint64_t dst_offset, uint64_t bytes, const uint32_t values[4], uint32_t stride_words = 1);
    // Flushes pending clears/batches and resets cached pass state before an external GPU pass writes to encoder_.
    void prepare_external_pass() {
        ring_coalescer_.flush(encoder_); clamp_batch_.close(); dispatch_clamp_batch_.close();
        tracker_.flush_pending_clears(); tracker_.end_render_pass(); drain_events();
        compute_pipeline_bound_ = 0; compute_groups_.clear(); compute_pass_valid_ = false;
    }

    // Emits a WriteTexture packet into this command list's encoder stream (G49b).
    void WriteTexture(uint32_t texture_id, uint32_t mip_level, uint32_t origin_x, uint32_t origin_y,
                      uint32_t origin_z, uint32_t width, uint32_t height, uint32_t depth_or_layers,
                      uint32_t bytes_per_row, uint32_t rows_per_image, const void* data, uint32_t data_len);
    // Unifies guest command-list depth/stencil writes (CopyResource, CopyTextureRegion, ResolveSubresource,
    // ClearDepthStencilView) and pre-read flushes with `depth_twin_` / `stencil_twin_` (depth_twin_helpers.cpp).
    void note_depth_written(uint32_t texture_id, uint32_t base_mip, uint32_t mips, uint32_t base_layer,
                            uint32_t layers, bool include_stencil = true);
    void note_depth_cleared(uint32_t texture_id, uint32_t clear_flags, uint32_t base_mip, uint32_t mips,
                            uint32_t base_layer, uint32_t layers, bool full_subresource = true);
    void flush_depth_and_stencil_twins(uint32_t texture_id);
    const DepthTwinTracker& depth_twin_tracker() const noexcept { return depth_twin_; }
    const DepthTwinTracker& stencil_twin_tracker() const noexcept { return stencil_twin_; }

    // ExecuteCommandLists: re-reads descriptor memory of memory-backed bind groups (prelude receives samplers).
    uint32_t refresh_memory_bind_groups(CommandEncoder& prelude);
    // ExecuteCommandLists: once submitted, recorded bind groups/resources no longer hold back deferred destroys.
    void mark_submitted();

    // Inspection.
    uint64_t diagnostics() const noexcept { return diagnostics_; }
    uint64_t state_diagnostics() const noexcept { return tracker_.diagnostics(); }        // pso::StateDiag
    uint64_t pipeline_diagnostics() const noexcept { return tracker_.pipeline_diagnostics(); }  // pso::PipelineDiag
    const std::vector<d3d::UsageConflict>& usage_conflicts() const noexcept { return usage_conflicts_; }
    const d3d::CommandListStateTracker& resource_states() const noexcept { return resource_states_; }
    const BridgeStats& stats() const noexcept { return stats_; }
    // The root-constant ring laps this recording wrote into (ExecuteCommandLists splits the
    // executor's span between lists of different laps; gpu/ring_span_guard.h).
    const RingLapRange& ring_laps() const noexcept { return ring_laps_; }
    // Times the recording has executed since its Reset (refresh_memory_bind_groups counts them).
    uint32_t executions() const noexcept { return executions_; }
    const ro_pack_reuse::Segments& ro_pack_segments() const noexcept { return ro_pack_segments_; }  // #2419
    // The unresolved entries of the last bind group bound with null_bound_unresolved (diagnostics).
    const std::string* last_unresolved_detail() const noexcept { return last_unresolved_detail_; }
    // Bitmask of UnresolvedReasonKind values from the last bind call that moved null_bound_unresolved.
    uint32_t last_unresolved_reason_mask() const noexcept { return last_unresolved_reason_mask_; }
    const pso::TrackerStats& tracker_stats() const noexcept { return tracker_.stats(); }
    const DispatchClampBatch& dispatch_clamp_batch() const noexcept { return dispatch_clamp_batch_; }
    const RingWriteCoalescer& ring_coalescer() const noexcept { return ring_coalescer_; }

private:
    friend class StateBridgeDevice; friend struct prune::StateBridgePruner;
    // Applies the RT gate and binds the arena group (3) for an RT-class compute pipeline; false: skipped.
    bool prepare_rt_dispatch(ComputePipelineState* state, const ro_pack::Slice* ro_pack_slice = nullptr,
                             const st_spill::Slice* st_spill_slice = nullptr, bool include_mesh_output = false,
                             d3d::BindPoint bind_point = d3d::BindPoint::Compute, const dyn_heap::Bindings* dyn = nullptr, const ro_pack_direct::Bindings* ro_direct = nullptr);
    // Packs `ro_pack` entries into a pooled mega-buffer slice, writes the header, and emits GPU-side
    // copy passes strictly outside any open render pass; returns true with `*out_slice` populated and,
    // for a layout with direct alternates and a non-null `out_direct`, the views bound there.
    bool prepare_ro_pack(d3d::BindPoint bind_point, StateBridgeDevice::PipelineLayoutRecord* layout,
                         const d3d::BindGroupPlan* ro_pack_plan, bool end_open_render_pass, ro_pack::Slice* out_slice,
                         ro_pack_direct::Bindings* out_direct = nullptr);
    // Prepares `st_spill` spillover buffer slice, writes 8-word headers, clears dirty bitmasks,
    // and stages scatter ops for post-dispatch flush; returns true with `*out_slice` populated.
    bool prepare_st_spill(d3d::BindPoint bind_point,
                          StateBridgeDevice::PipelineLayoutRecord* layout,
                          const d3d::BindGroupPlan* st_spill_plan,
                          st_spill::Slice* out_slice,
                          uint64_t shader_hash = 0);
    // Runs the staged `st_spill` dispatch's cached post-dispatch scatter passes (and render-out fallbacks).
    void flush_st_spill();
    std::vector<std::pair<uint64_t, uint64_t>> rt_ranges_;
    d3d::BindGroupCache ro_pack_resolve_cache_;
    std::vector<ro_pack::ResolvedEntry> ro_pack_resolved_scratch_; std::vector<uint32_t> ro_pack_strides_; sbuf_stride::WrittenMask sbuf_stride_written_; bool bind_sbuf_stride_entry(const StateBridgeDevice::GroupLayoutRecord& group, const d3d::CachedBindGroup& cached, uint32_t binding, CommandEncoder& side, GpuBindGroupEntry2* out);
    ro_pack::PackPlan ro_pack_plan_scratch_;
    ro_pack_direct::Scratch ro_direct_scratch_;
    std::vector<uint32_t> ro_pack_pin_scratch_;
    CopyParamsCache copy_params_;  // copy dispatch params already in the ring this recording (#2419)
    ro_pack_reuse::Segments ro_pack_segments_;  // cached ro_pack sets' copies in encoder_ (ro_pack_reuse.h)
    // Dynamic descriptor heap view (dyn_heap_bridge.h): bindings, arena refreshes, and list serial.
    bool prepare_dyn_heap(dyn_heap::Bindings* out);
    void note_dyn_heap_writes();
    bool emit_home_copies(bool in);  // #2419: sync relocation homes before/after compute/graphics passes
    bool emit_home_copies_list(std::span<const storage_home_reloc::HomeEntry> entries, bool in, bool record_writeback);
    bool collect_graphics_homes_needing_in(std::vector<storage_home_reloc::HomeEntry>* out_in);
    void flush_pass_home_writebacks();
    uint64_t dyn_list_serial_ = 0;
    std::vector<dyn_heap::CopyOp> dyn_copies_scratch_;
    d3d::BindGroupCache st_spill_resolve_cache_;
    std::vector<st_spill::ResolvedTarget> st_spill_resolved_scratch_;
    st_spill::SpillPlan st_spill_plan_scratch_;
    std::vector<uint32_t> st_spill_pin_scratch_;
    st_spill::Slice pending_st_spill_slice_{};
    bool pending_st_spill_active_ = false;
    struct BoundGroup {
        static constexpr size_t kInlineOffsets = 12;
        uint32_t bind_group_id = 0;
        std::array<uint32_t, kInlineOffsets> inline_offsets{};
        uint32_t offset_count = 0; uint8_t meta_flags = 0;  // scan mode for metadata vectors (bind_group_hot_meta.h)
        std::vector<uint32_t> heap_offsets;
        uint32_t null_write_entries = 0;  // writable storage bindings of the group bound null
        std::vector<WrittenTexture> written;  // textures a writable storage view of the group names
        // #2419 writer trace only (indirect_writer_trace.h): writable storage buffer bindings.
        struct WrittenBuffer {
            uint32_t id = 0;
            uint64_t offset = 0;
            uint64_t bytes = 0;
        };
        std::vector<WrittenBuffer> written_buffers;
        std::vector<WrittenBuffer> home_writes;  // writable storage bindings of a relocation home (#2419)
        std::vector<WrittenBuffer> home_reads;   // read-only storage bindings of a relocation home (#2419)
        storage_home_reloc::WritableBufList writable_storage;  // R6 #5a: compute writable UAV buffer IDs
        // #663: the cache entry bound (its key hash; 0 for an empty group) so shared groups rebind on change.
        uint64_t member = 0;

        const uint32_t* offsets_data() const noexcept {
            return offset_count <= kInlineOffsets ? inline_offsets.data() : heap_offsets.data();
        }
        uint32_t offsets_size() const noexcept { return offset_count; }
        bool same_offsets(const uint32_t* ptr, uint32_t count) const noexcept {
            return offset_count == count &&
                   (count == 0 || std::memcmp(offsets_data(), ptr, count * sizeof(uint32_t)) == 0);
        }
        void assign_offsets(const uint32_t* ptr, uint32_t count) {
            offset_count = count;
            if (count <= kInlineOffsets) {
                if (count != 0) std::memcpy(inline_offsets.data(), ptr, count * sizeof(uint32_t));
                heap_offsets.clear();
            } else {
                heap_offsets.assign(ptr, ptr + count);
            }
        }
        void clear_offsets() noexcept { offset_count = 0; heap_offsets.clear(); }
    };
    struct VertexBinding {
        uint32_t buffer_id = 0;
        uint64_t offset = 0;
    };

    bool writable() noexcept;
    void drain_events();
    void emit_begin_render_pass(const pso::RenderPassDesc& pass);
    void end_usage_scope();
    void invalidate_pass_bindings();
    bool apply_bind_groups(d3d::BindPoint bind_point,
                           StateBridgeDevice::PipelineLayoutRecord* layout,
                           const StateBridgeDevice::SharedBindGroupPlans& plans,
                           std::vector<BoundGroup>* bound,
                           bool track_usage);
    bool emit_bind_group(d3d::BindPoint bind_point,
                         const StateBridgeDevice::GroupLayoutRecord& group,
                         d3d::CachedBindGroup* cached,
                         const StateBridgeDevice::SharedBindGroupPlans& plans,
                         size_t plan_index);
    // The CreateBindGroup2 entries for `cached` (samplers are interned through `side`).
    // ROADMAP N2 (#3380): binds entry i when its join reads a raw root SRV past the view's word phase.
    bool bind_root_phase_entry(const StateBridgeDevice::GroupLayoutRecord& group, size_t i, const d3d::BindGroupEntry& e,
                               GpuBindGroupEntry2* out);
    void gpu_entries(const StateBridgeDevice::GroupLayoutRecord& group, const d3d::CachedBindGroup& cached,
                     CommandEncoder& side, std::vector<GpuBindGroupEntry2>* out,
                     uint64_t shader_hash = 0, uint32_t group_index = 0);
    uint64_t shader_hash_for_visibility(d3d::BindPoint bind_point, uint32_t visibility) const noexcept;
    // G66 (#691): true when a relocation `cached` was emitted with now resolves to another home.
    bool relocations_moved(d3d::CachedBindGroup* cached);
    // Also lists the (buffer id, offset) of every bound home in `homes` when given.
    bool binds_relocation_home(const d3d::CachedBindGroup& cached,
                               std::vector<std::pair<uint32_t, uint64_t>>* homes = nullptr) const;
    // G66 (#691): true when `cached` binds a texture or buffer the device destroyed since it was built.
    bool binds_retired(d3d::CachedBindGroup* cached) const;
    // G66 partly-held mip chains: hash of (texture, clamped base mip) over a group's texture entries,
    // and whether a cached group's clamps changed since it was emitted (the residency epoch moved).
    uint64_t residency_key(const d3d::CachedBindGroup& cached) const;
    bool residency_changed(d3d::CachedBindGroup* cached) const;
    // Relocations and interned views the last gpu_entries call made.
    std::vector<d3d::CachedBindGroup::Relocation> pending_relocations_;
    dynamic_cbv::PendingState pending_dyn_;
    std::vector<uint32_t> pending_view_ids_;
    std::vector<GpuBindGroupEntry2> scratch_gpu_entries_;
    std::vector<uint32_t> gpu_entry_pin_scratch_;
    std::vector<uint32_t> warm_evict_scratch_;
    // #663 accounting (BridgeStats::bind_groups_same_as_prev / _offsets_only): a digest of the last
    // group created per group layout id (#2419: not a copy of its entries, one per list and layout).
    void note_created_entries(const StateBridgeDevice::GroupLayoutRecord& group,
                              const std::vector<GpuBindGroupEntry2>& entries, const d3d::BindGroupPlan* plan);
    struct CreatedEntriesDigest {
        size_t count = 0;
        uint64_t hash = 0;                     // the entries with buffer offsets zeroed
        std::vector<uint64_t> buffer_offsets;  // the buffer entries' offsets, in order
        std::vector<GpuBindGroupEntry2> entries;  // only while bind_group_create_log is enabled
    };
    std::unordered_map<uint32_t, CreatedEntriesDigest> last_created_entries_;
    std::vector<uint64_t> created_offsets_scratch_;
    // #663 (BridgeOptions::share_bind_groups): bind groups named by several cache entries. Keys carry
    // descriptor table bases and root view addresses, which ring allocators move per draw, so different
    // keys often build the same entries. Such a miss binds the live group with the same layout, flags
    // and entries instead of creating one; each group counts the cache entries naming it, and a retire
    // destroys it only with the last (release_bind_group_locked). A shared group's content never
    // changes: refresh_memory_bind_groups gives an entry whose descriptor words changed a group of its
    // own (MemoryBindGroup::set_offsets), and drops an unshared group it rewrites from the registry.
    // Groups with storage redirects are never shared. cache_mutex_.
    struct SharedBindGroup {
        uint64_t hash = 0;
        uint32_t refs = 0;
        uint32_t layout_id = 0;
        uint32_t flags = 0;
        std::vector<GpuBindGroupEntry2> entries;
    };
    std::unordered_map<uint32_t, SharedBindGroup> shared_groups_;  // gpu id -> group
    std::unordered_map<uint64_t, uint32_t> shared_by_content_;     // content hash -> gpu id
    // Drops one reference to bind group `id`: true when it may be destroyed now (not shared, or the
    // last reference and not parked in the device warm pool). Any warm-pool victims evicted to make
    // room are appended to `warm_evicted` (when non-null).
    bool release_bind_group_locked(uint32_t id, bool allow_warm_park = true,
                                   std::vector<uint32_t>* warm_evicted = nullptr,
                                   bool count_budget_evict = false);
    void invalidate_resources_locked(std::span<const uint32_t> resource_ids,
                                     std::span<const uint32_t> view_ids,
                                     std::vector<uint32_t>* retired_bgs);
    bool try_invalidate_immediately(std::span<const uint32_t> resource_ids,
                                    std::span<const uint32_t> view_ids,
                                    std::vector<uint32_t>* retired_bgs);
    void queue_invalidation(std::span<const uint32_t> resource_ids, std::span<const uint32_t> view_ids);
    void drain_invalidations_locked(bool include_budget_evictions = true);
    uint64_t budget_owner_id() const noexcept { return budget_owner_id_; }
    void pin_budget_bind_group_locked(uint32_t bg_id);
    void note_prepinned_budget_bind_group_locked(uint32_t bg_id);
    void track_and_pin_budget_bind_group_locked(uint32_t bg_id);
    void unpin_all_budget_bind_groups_locked();
    void try_unpin_if_executed();
    void evict_budget_bind_groups_locked(std::span<const uint32_t> candidate_ids,
                                         std::vector<uint32_t>* to_destroy);
    bool try_evict_budget_bind_groups(std::span<const uint32_t> candidate_ids,
                                      std::vector<uint32_t>* to_destroy);
    void queue_budget_eviction(std::span<const uint32_t> candidate_ids);
    // Drops `bg_id` from the open pass's bound / usage-scoped groups. Those belong to the recording
    // thread, which writes them without cache_mutex_: a try_* call from another thread queues it
    // for that thread's next drain_invalidations_locked() instead.
    void forget_bound_bind_group_locked(uint32_t bg_id);
    void note_recorded_resource(uint32_t resource_id);
    // The recorded half of note_recorded_resource only (recorded_mutex_, a leaf): safe under the
    // device's bridges_mutex_, unlike the device's note_resource_used (retire_mutex_, #2419).
    void add_recorded_resource(uint32_t resource_id);
    // note_recorded_resource for each id in order (zeros skipped), each lock taken once (#663).
    void note_recorded_resources(std::span<const uint32_t> resource_ids);
    bool has_recorded_resource(uint32_t resource_id) const;
    const CommandEncoder& encoder() const noexcept { return encoder_; }
    void clear_recorded_resources(bool executed);
    void pin_in_frame_until_submitted();
    void note_bind_group_used_locked(const d3d::CachedBindGroup& cached, uint32_t bind_group_id, uint64_t bg_key = 0, bool allow_dedup = false);
    void sync_bound_textures(const StateBridgeDevice::GroupLayoutRecord& group, const d3d::CachedBindGroup& cached, CommandEncoder& target, RecordingTextureSyncDedup* dedup = nullptr);
    void add_usage(const d3d::BindGroupEntry& entry, const d3d::ShaderBinding& join);
    GpuTextureViewDesc texture_view_desc(const d3d::ViewDescriptor& view);
    uint32_t upload_root_constants(d3d::BindPoint bind_point, uint32_t parameter_index, uint32_t dword_offset = 0, bool defer_flush = false);
    // allocate_root_constants for this recording: notes the lap (ring_laps_) and the wrap diagnostic.
    uint32_t allocate_ring(uint32_t bytes, bool* wrapped = nullptr);
    void sync_uav_dummy_target();
    bool prepare_render_draw();
    // Ends the render pass and binds the compute PSO and its bind groups (null: nothing to dispatch).
    ComputePipelineState* prepare_compute_dispatch();
    ComputePipelineState* prepare_compute_dispatch(ComputePipelineState* state, d3d::BindPoint bind_point);
    // G66 mesh pipelines: the mesh stage's compute pipeline and bindings (output group included),
    // and the draw's render pass and bindings. False when they cannot be prepared.
    bool prepare_mesh_stage();
    bool prepare_mesh_draw();
    bool is_rect_list_expanded_draw() const noexcept;
    // G66: emits the clamp pass for `e` (count commands) and returns the ring offset of its output.
    bool emit_indirect_clamp(const IndirectExecution& e, uint32_t count, uint32_t* ring, uint32_t* out_offset,
                             bool rect_list_expand = false, uint32_t split_slots = 0);
    // The root-constant pass of an execution with constant arguments; returns the chunk's ring offset.
    bool emit_indirect_constants(const IndirectExecution& e, uint32_t count, uint32_t* chunk_offset,
                                 uint32_t* window_bytes);
    void apply_input_assembler(bool indexed);

    // #482: a compute storage-texture binding redirected to an intermediate texture in the stage's storage format.
    struct StorageRedirect {
        size_t entry = 0;            // index in the bind group's entries
        uint32_t texture = 0;        // real texture
        uint32_t intermediate = 0;   // bound instead
        uint8_t format = 0;          // real texture's format
        uint8_t storage_format = 0;  // the stage's (and the intermediate's) format
        uint8_t dimension = 0;       // GpuTextureViewDimension: 2D, 2D array or 3D
        uint8_t access = 0;          // GpuStorageTextureAccess
        uint32_t mip = 0; uint32_t base_layer = 0; uint32_t layer_count = 1;
        uint32_t extent[3] = {1, 1, 1};  // texels of the view (z: depth or layers)
        bool depth_twin = false; bool render_copy_out = false; bool atomic_image = false;
        uint8_t depth_format = 0; bool stencil_twin = false;
        DepthTwinEncoding depth_encoding = static_cast<DepthTwinEncoding>(0);
        bool same_target(const StorageRedirect& o) const noexcept {
            return entry == o.entry && texture == o.texture && intermediate == o.intermediate && format == o.format &&
                   storage_format == o.storage_format && dimension == o.dimension && mip == o.mip &&
                   base_layer == o.base_layer && layer_count == o.layer_count && stencil_twin == o.stencil_twin &&
                   depth_encoding == o.depth_encoding && render_copy_out == o.render_copy_out && atomic_image == o.atomic_image;
        }
    };
    bool storage_redirect(const GpuBindGroupLayoutEntry& layout, uint32_t resource_id, const TextureInfo& info, uint8_t own_format, const GpuTextureViewDesc& view, CommandEncoder& side, bool allow_render_copy_out, StorageRedirect* out);
    bool try_atomic_image_redirect(size_t entry_index, const GpuBindGroupLayoutEntry& layout, uint32_t resource_id, bool known, const TextureInfo& info, uint8_t own_format, const GpuTextureViewDesc& view, CommandEncoder& side, GpuBindGroupEntry2* out);
    void emit_atomic_image_conversion(const StorageRedirect& r, bool into_buffer);
    void mesh_compute_prologue(ComputePipelineState* stage, bool copy_in_write_only, std::vector<StorageRedirect>* active);
    // Sets the stage's pipeline and bind groups again after helper dispatches in its compute pass.
    void rebind_compute_stage(ComputePipelineState* state, d3d::BindPoint bind_point);
    void mesh_compute_epilogue(ComputePipelineState* stage, std::vector<StorageRedirect>* active);
    // The census's idle count (StateBridgeDevice::note_intermediates_used): `active` is bound now.
    void note_redirects_used(const std::vector<StorageRedirect>& active);
    // Emits one conversion dispatch: real -> intermediate (`into_intermediate`) or back.
    void emit_storage_conversion(const StorageRedirect& r, bool into_intermediate);
    // Copies `r.intermediate` back into `r.texture` via fullscreen render pass (no STORAGE_BINDING).
    void emit_storage_render_out(const StorageRedirect& r);
    // Backlog 35: compute storage binding of a depth texture via colour twin (fills `out` on true).
    bool depth_twin_redirect(const GpuBindGroupLayoutEntry& layout, uint32_t resource_id, const TextureInfo& info,
                             const GpuTextureViewDesc& view, CommandEncoder& side, StorageRedirect* out);
    // Depth plane -> twin (compute), skipped while the twin is known equal; twin -> depth plane (draw).
    bool emit_depth_twin_in(const StorageRedirect& r);
    void emit_depth_twin_out(const StorageRedirect& r);
    void emit_depth_twin_out_sub(const StorageRedirect& r, uint32_t mip, uint32_t layer);
    // Writes the twin's pending subresources of `texture` back into it (before a copy out of it).
    void flush_depth_twin(uint32_t texture);
    // The last redirect that twinned each depth texture (its twin and formats), for flush_depth_twin.
    std::unordered_map<uint32_t, StorageRedirect> depth_twin_flush_;
    DepthTwinTracker depth_twin_;
    // Backlog 35: the same bookkeeping for the stencil plane (Stale / Synced / TwinNewer per subresource).
    bool emit_stencil_twin_in(const StorageRedirect& r);
    void emit_stencil_twin_out(const StorageRedirect& r);
    void emit_stencil_twin_out_sub(const StorageRedirect& r, uint32_t mip, uint32_t layer);
    void flush_stencil_twin(uint32_t texture);
    std::unordered_map<uint32_t, StorageRedirect> stencil_twin_flush_;
    DepthTwinTracker stencil_twin_;
    // Fragment-stage redirects of the open render pass: converted out when the pass ends.
    std::vector<StorageRedirect> pass_redirects_;
    std::vector<WrittenTexture> dispatch_written_;  // see take_written_textures

    StateBridgeDevice& device_;
    CommandEncoder& encoder_;
    pso::CommandListStateTracker tracker_;
    d3d::RootArgumentState root_args_;
    d3d::BindGroupCache bind_groups_;
    d3d::CommandListStateTracker resource_states_;
    d3d::UsageScope usage_scope_;
    std::vector<d3d::UsageConflict> usage_conflicts_;

    bool open_ = false;
    GraphicsPipelineState* graphics_pso_ = nullptr;
    ComputePipelineState* compute_pso_ = nullptr;
    MeshPipelineState* mesh_pso_ = nullptr;
    uint64_t active_compute_shader_ = 0;
    std::unordered_map<uint32_t, uint32_t> empty_bind_groups_;  // group layout id -> bind group id
    // Bind groups recorded over descriptor memory: encoder entry offsets and build inputs.
    struct MemoryBindGroup {
        size_t entries_offset = 0;  // byte offset of the GpuBindGroupEntry2 array in encoder_
        const StateBridgeDevice::GroupLayoutRecord* group = nullptr;
        StateBridgeDevice::SharedBindGroupPlans plans;
        size_t plan_index = 0;
        d3d::CachedBindGroup built;
        bool invalidated = false;
        // #663: binds a relocation home (BridgeOptions::relocation_home) and its resolved epoch.
        bool binds_home = false;
        uint64_t relocation_epoch = 0;
        std::vector<std::pair<uint32_t, uint64_t>> homes;  // the bound homes (buffer id, offset)
        // #663: per cache entry (key hash, gpu id), encoder offsets of SetBindGroup2 bind_group_id
        // fields; shared groups with changed words are recreated under a new id and repointed.
        uint64_t key_hash = 0;
        uint64_t shader_hash = 0;
        std::vector<size_t> set_offsets;
        std::vector<StorageRedirect> recorded_redirects;
        std::vector<GpuBindGroupEntry2> logged_entries;  // bind_group_create_log: entries before the next refresh
        dynamic_cbv::MemoryDynamicState dyn;
    };
    std::vector<MemoryBindGroup> memory_groups_;
    std::unordered_map<uint64_t, size_t> memory_group_index_;  // (key hash, gpu id) -> memory_groups_ index
    size_t last_memory_group_ = ~size_t{0};  // memory_groups_ index the last note_memory_group returned
    // Bind groups refresh_memory_bind_groups created for one entry of a shared group: destroyed at Reset.
    std::vector<uint32_t> refresh_owned_ids_;
    std::vector<uint32_t> refresh_member_ids_;  // refresh_memory_bind_groups scratch
    std::vector<uint32_t> used_ids_scratch_;  // note_bind_group_used_locked (cache_mutex_)
    mutable std::mutex cache_mutex_;
    mutable std::mutex pending_mutex_;
    mutable std::mutex recorded_mutex_;
    std::unordered_set<uint32_t> recorded_resources_;
    bool executed_ = false;
    std::vector<uint32_t> pending_invalidated_resources_;
    std::vector<uint32_t> pending_invalidated_views_;
    std::vector<uint32_t> pending_budget_evictions_;
    std::vector<uint32_t> pending_bound_forgets_;  // forget_bound_bind_group_locked from another thread
    bool foreign_cache_access_ = false;            // a try_* call from another thread (cache_mutex_)
    std::unordered_set<uint64_t> invalidated_key_hashes_;
    std::vector<uint32_t> invalidated_bgs_to_retire_;
    std::atomic<uint64_t> pending_invalidation_epoch_{0};
    uint64_t seen_invalidation_epoch_ = 0;
    std::atomic<uint64_t> pending_budget_epoch_{0};
    uint64_t seen_budget_epoch_ = 0;
    std::atomic<size_t> pending_budget_count_{0};
    uint64_t budget_owner_id_ = 0;
    std::vector<uint32_t> pinned_budget_bgs_;
    std::unordered_set<uint32_t> pinned_budget_set_;
    // Storage redirects the last gpu_entries call made, and those of each bind group (by gpu id).
    std::vector<StorageRedirect> pending_redirects_;
    uint32_t pending_null_writes_ = 0;  // null writable storage bindings of the last gpu_entries call
    std::unordered_set<uint32_t> null_storage_pipelines_;  // compute pipelines already counted
    // True (and counted) when a bound group has a null writable storage binding: the dispatch is dropped.
    bool drop_null_storage_dispatch(uint32_t pipeline_id);
    // #2419 writer trace (indirect_writer_trace.h, opt-in): bound compute groups' writable storage
    // buffers for a dispatch of `state` (emitted/dropped), and ExecuteIndirect pre-clamp read-back.
    void trace_compute_writes(const ComputePipelineState* state, bool indirect, bool emitted);
    void trace_writer_after();  // the "after" read-backs of the writer samples trace_compute_writes began
    void trace_indirect_sample(const IndirectExecution& e);
    std::vector<writer_trace::WriterSample*> pending_writer_samples_;
    // BridgeOptions::slot_trace_keys: set by prepare_render_draw for a traced draw; trace_slots logs
    // one bind group of it and keeps its table slots, compared again at refresh_memory_bind_groups.
    struct SlotTrace {
        const d3d::DescriptorHeap* heap = nullptr;
        uint32_t index = 0;
        uint32_t binding = 0;
        std::vector<uint8_t> words;
        uint64_t cb_va = 0;  // a CBV slot's address (its contents are compared too)
        std::vector<uint8_t> cb_bytes;
    };
    bool slot_trace_draw_ = false;
    std::vector<SlotTrace> slot_traces_;
    bool slot_trace_wanted();
    void trace_slots(d3d::BindPoint bind_point, size_t group, const d3d::BindGroupPlan& plan,
                     const d3d::CachedBindGroup& built);
    void trace_slots_at_execute();
    std::array<uint32_t, pso::kMaxColorTargets + 1> om_attachments_{};  // texture ids of the bound RTVs + DSV
    uav_draw_target::Target uav_dummy_target_{};  // active cached dummy target for 0-RTV/0-DSV UAV draws
    std::unordered_map<uint32_t, std::vector<StorageRedirect>> redirects_;
    // Superset filters of the ids memory_groups_ (entry resources, view resources, counters, view ids)
    // and redirects_ (textures, intermediates) reference, kept next to the containers they shadow.
    // invalidate_resources_locked runs for every bridge on every resource retire (an address-texture
    // LRU churns thousands per second in game); a retire whose ids are all unset cannot match, so the
    // scans are skipped. Bits are only added between scans; a full scan rebuilds them.
    struct InvalidationIdFilter {
        static constexpr size_t kBits = size_t{1} << 14;
        std::array<uint64_t, kBits / 64> bits{};
        static size_t bit(uint32_t id, bool view) noexcept {
            return static_cast<size_t>(((id + (view ? 0x5bd1e995u : 0u)) * 0x9E3779B1u) >> 12) & (kBits - 1);
        }
        void clear() noexcept { bits.fill(0); }
        void set(uint32_t id, bool view) noexcept {
            if (id != 0) {
                const size_t b = bit(id, view);
                bits[b >> 6] |= uint64_t{1} << (b & 63);
            }
        }
        bool may_hold(uint32_t id, bool view) const noexcept {
            const size_t b = bit(id, view);
            return id != 0 && ((bits[b >> 6] >> (b & 63)) & 1u) != 0;
        }
        bool may_hold_any(std::span<const uint32_t> resource_ids, std::span<const uint32_t> view_ids) const noexcept {
            for (const uint32_t id : resource_ids) {
                if (may_hold(id, false)) {
                    return true;
                }
            }
            for (const uint32_t id : view_ids) {
                if (may_hold(id, true)) {
                    return true;
                }
            }
            return false;
        }
    };
    InvalidationIdFilter memory_filter_;
    InvalidationIdFilter redirect_filter_;
    void note_memory_group_ids(const d3d::CachedBindGroup& built) noexcept;
    void note_redirect_ids(const std::vector<StorageRedirect>& redirects) noexcept;
    static constexpr size_t kNoPacket = ~size_t{0};  // created by an earlier recording
    // Returns the group's memory_groups_ index (also in last_memory_group_).
    size_t note_memory_group(const StateBridgeDevice::GroupLayoutRecord& group,
                             const StateBridgeDevice::SharedBindGroupPlans& plans,
                             size_t plan_index,
                             const d3d::CachedBindGroup& cached,
                             size_t entries_offset, const std::vector<GpuBindGroupEntry2>* entries = nullptr);

    // Input assembler state.
    std::array<VertexBinding, pso::kMaxVertexBuffers> vertex_buffers_{};
    std::array<VertexBinding, pso::kMaxVertexBuffers> pass_vertex_buffers_{};
    uint32_t active_vertex_slots_ = 0;
    d3d12_xs::D3D12IndexBufferView index_buffer_{};
    d3d12_xs::D3D12IndexBufferView pass_index_buffer_{};

    // State applied in the open WebGPU pass.
    bool render_pass_open_ = false, compute_pass_valid_ = false;
    size_t render_pass_begin_at_ = kNoPacket;  // encoder offset of the open pass's BeginRenderPass
    uint32_t compute_pipeline_bound_ = 0;
    std::vector<BoundGroup> render_groups_, compute_groups_;
    std::unordered_set<uint32_t> scoped_bind_groups_;  // bind groups already added to the usage scope
    barrier_filter::ActivePassResources pass_resources_;  // open render-pass resources (B1 barrier filter)
    IndirectClampBatch clamp_batch_;  // backlog 41: batched indirect draw clamps
    DispatchClampBatch dispatch_clamp_batch_;
    storage_home_reloc::PassTracker pass_home_tracker_;
    RecordingTextureSyncDedup tex_sync_dedup_;
    bind_group_hot_meta::ClHotState cl_hot_;
    RuntimeGroup3MruSlot group3_mru_;
    RingWriteCoalescer ring_coalescer_;
    bool pending_unknown_texture_ = false;
    // Active ExecuteIndirect constant-arg ring offset per (bind point, root param), overriding CPU values.
    struct RootConstantOverride {
        uint32_t offset = 0;
        bool valid = false;
    };
    std::array<std::array<RootConstantOverride, d3d::kMaxRootParameters>, d3d::kBindPointCount> root_override_{};
    // Root constants last uploaded per (bind point, parameter, dword_offset): values + ring offset.
    struct RootConstantUpload {
        static constexpr size_t kInlineValues = d3d::kMaxRootSignatureDwords;
        std::array<uint32_t, kInlineValues> inline_values{};
        uint32_t value_count = 0;
        std::vector<uint32_t> heap_values;
        uint32_t offset = 0;
        uint32_t parameter_index = 0;
        uint32_t dword_offset = 0;
        bool valid = false;

        bool matches(std::span<const uint32_t> values) const noexcept;
        void assign(std::span<const uint32_t> values);
    };
    static constexpr size_t kSlicedRootUploadSlots = 16;
    std::array<std::array<RootConstantUpload, d3d::kMaxRootParameters>, d3d::kBindPointCount> root_uploads_{};
    std::array<std::array<RootConstantUpload, kSlicedRootUploadSlots>, d3d::kBindPointCount> sliced_root_uploads_{};
    std::array<uint32_t, d3d::kBindPointCount> sliced_root_upload_next_{};
    RingLapRange ring_laps_{};
    uint32_t executions_ = 0;

    uint64_t diagnostics_ = 0;
    BridgeStats stats_{};
    IndirectSkipReason last_indirect_skip_ = IndirectSkipReason::None;
    const std::string* last_unresolved_detail_ = nullptr;
    uint32_t last_unresolved_reason_mask_ = 0;
};

}  // namespace playgta6::gpu::bridge
