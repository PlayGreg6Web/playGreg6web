// Standard WebGPU 1.0 shadow-buffer redirect for AMD RDNA2 `MIMG image_atomic_*` UAV textures.
//
// WebGPU 1.0 has no atomic operations on storage textures (`texture_storage_*<r32uint>`). The
// offline shader translator lowers any texture targeted by `image_atomic_*` to a standard
// `var<storage, read_write> uav_texK_: array<atomic<u32>>` binding with a 4-dword header
// `[width, height, depth_or_layers, flags]` followed by texels at `4u + (z * h + y) * w + x`,
// reflected as `kind: "storage"` with `view_dimension: "2d" | "2d-array" | "3d"`.
//
// This module owns:
//   - Format / dimension planning (`plan_redirect`) for both compute and fragment stages.
//   - Built-in WebGPU 1.0 WGSL copy-in (texture -> shadow buffer), compute copy-out (shadow buffer
//     -> core `r32uint`/`r32sint`/`r32float` storage texture), and fullscreen render-pass copy-out
//     (shadow buffer -> renderable `r8uint`/`r16uint`/`r8sint`/`r16sint`/`r16float`/`r32*` texture
//     lacking STORAGE_BINDING).
//   - Bounded LRU cache of shadow buffers, pipelines, and conversion bind groups with clean
//     retirement on guest texture destroy.
#pragma once

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/pso_cache.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::atomic_image_redirect {

inline constexpr uint64_t kHeaderBytes = 16ull;
inline constexpr uint64_t kMinBufferBytes = 256ull;
// Default WebGPU maxStorageBufferBindingSize is 128 MiB; stay strictly within core limits.
inline constexpr uint64_t kMaxBufferBytes = 128ull * 1024ull * 1024ull;
inline constexpr size_t kMaxShadowBuffers = 256u;
inline constexpr size_t kMaxConversionGroups = 512u;

struct Plan {
    bool supported = false;
    bool render_copy_out = false;
    uint8_t format = 0;       // WgpuTextureFormat
    uint8_t dimension = 0;    // GpuTextureViewDimension (Dim2D, Dim2DArray, Dim3D)
    uint32_t mip = 0;
    uint32_t base_layer = 0;
    uint32_t layer_count = 1;
    uint32_t extent[3] = {1, 1, 1};
    uint64_t buffer_bytes = 0;
};

struct Pipeline {
    uint32_t group_layout = 0;
    uint32_t pipeline = 0;
};

// Plans a shadow-buffer redirect for a `GpuBindingLayoutType::Buffer` (`Storage`) entry carrying a
// non-zero `view_dimension` (reflected from an atomic-image shader binding).
Plan plan_redirect(const GpuBindGroupLayoutEntry& layout,
                   uint8_t own_format,
                   uint32_t width,
                   uint32_t height,
                   uint32_t depth_or_array_size,
                   uint32_t mip_levels,
                   uint32_t sample_count,
                   GpuTextureDimension tex_dim,
                   bool has_storage,
                   bool has_render_target,
                   const GpuTextureViewDesc& view) noexcept;

// Computes the exact shadow buffer byte size for a redirected view's texel extent `(w, h, d)`.
uint64_t buffer_bytes_for_extent(const uint32_t extent[3]) noexcept;

// Standard WebGPU 1.0 WGSL shaders for texture <-> shadow-buffer synchronization.
std::string copy_in_wgsl(uint8_t format, uint8_t dimension);
std::string copy_out_wgsl(uint8_t format, uint8_t dimension);
std::string render_out_wgsl(uint8_t format);

// Thread-safe bounded LRU cache for atomic-image shadow buffers, helper pipelines, and bind groups.
class Cache {
public:
    using AllocateIdFn = std::function<uint32_t()>;
    using EmitObjectFn = std::function<void(uint32_t id, const std::function<void(CommandEncoder&)>& fn)>;

    Cache() = default;

    // Acquires (or creates) a `Storage | CopySrc | CopyDst` shadow buffer of at least `bytes`
    // bytes for `(texture_id, mip, base_layer, layer_count)`.
    uint32_t acquire_buffer(uint32_t texture_id,
                            uint32_t mip,
                            uint32_t base_layer,
                            uint32_t layer_count,
                            uint64_t bytes,
                            const AllocateIdFn& alloc_id,
                            const EmitObjectFn& emit_obj,
                            std::vector<uint32_t>* evicted_to_destroy);

    Pipeline copy_in_pipeline(uint8_t format,
                              uint8_t dimension,
                              const AllocateIdFn& alloc_id,
                              const EmitObjectFn& emit_obj);

    Pipeline copy_out_pipeline(uint8_t format,
                               uint8_t dimension,
                               const AllocateIdFn& alloc_id,
                               const EmitObjectFn& emit_obj);

    Pipeline render_out_pipeline(uint8_t format,
                                 uint32_t features,
                                 const AllocateIdFn& alloc_id,
                                 const EmitObjectFn& emit_obj);

    uint32_t copy_in_group(uint32_t layout,
                           uint8_t dimension,
                           uint32_t texture_id,
                           uint8_t format,
                           uint32_t buffer_id,
                           uint64_t buffer_bytes,
                           uint32_t mip,
                           uint32_t base_layer,
                           uint32_t layer_count,
                           const AllocateIdFn& alloc_id,
                           const EmitObjectFn& emit_obj,
                           std::vector<uint32_t>* evicted_to_destroy);

    uint32_t copy_out_group(uint32_t layout,
                            uint8_t dimension,
                            uint32_t buffer_id,
                            uint64_t buffer_bytes,
                            uint32_t texture_id,
                            uint8_t format,
                            uint32_t mip,
                            uint32_t base_layer,
                            uint32_t layer_count,
                            const AllocateIdFn& alloc_id,
                            const EmitObjectFn& emit_obj,
                            std::vector<uint32_t>* evicted_to_destroy);

    uint32_t render_out_group(uint32_t layout,
                              uint32_t buffer_id,
                              uint64_t buffer_bytes,
                              const AllocateIdFn& alloc_id,
                              const EmitObjectFn& emit_obj,
                              std::vector<uint32_t>* evicted_to_destroy);

    // Emits GPU commands to copy `texture -> buffer` (`into_buffer == true`) or `buffer -> texture`
    // (`into_buffer == false`, via compute or fullscreen render pass when `render_copy_out` is set).
    // Returns true if a fullscreen render pass was executed (caller must invalidate render/compute pass state).
    bool emit_conversion(CommandEncoder& encoder,
                         uint32_t texture_id,
                         uint32_t buffer_id,
                         uint8_t format,
                         uint8_t dimension,
                         uint32_t mip,
                         uint32_t base_layer,
                         uint32_t layer_count,
                         const uint32_t extent[3],
                         bool render_copy_out,
                         bool into_buffer,
                         uint32_t features,
                         const AllocateIdFn& alloc_id,
                         const EmitObjectFn& emit_obj,
                         const std::function<void(uint32_t)>& note_recorded,
                         std::vector<uint32_t>* evicted_to_destroy,
                         uint32_t* render_passes_added);

    // Retires all shadow buffers and conversion bind groups referencing any ID in `texture_ids`.
    // Appends retired shadow buffer IDs to `retired_buffers` and all IDs to destroy to `to_defer`.
    void retire_textures(const std::unordered_set<uint32_t>& texture_ids,
                         std::vector<uint32_t>* retired_buffers,
                         std::vector<uint32_t>* to_defer);

    void reset();

private:
    struct BufferKey {
        uint32_t texture_id = 0;
        uint32_t mip = 0;
        uint32_t base_layer = 0;
        uint32_t layer_count = 1;
        bool operator==(const BufferKey& o) const noexcept = default;
    };
    struct BufferKeyHash {
        size_t operator()(const BufferKey& k) const noexcept {
            uint64_t h = uint64_t{k.texture_id} * 0x9E3779B97F4A7C15ull;
            h ^= (uint64_t{k.mip} << 32) | uint64_t{k.base_layer};
            h *= 0xBF58476D1CE4E5B9ull;
            h ^= uint64_t{k.layer_count};
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };
    struct BufferEntry {
        uint32_t buffer_id = 0;
        uint64_t bytes = 0;
        uint64_t stamp = 0;
    };

    struct GroupKey {
        uint32_t layout = 0;
        uint32_t a = 0;  // texture_id or buffer_id
        uint32_t b = 0;  // buffer_id or texture_id (0 for render_out)
        uint32_t mip = 0;
        uint32_t base_layer = 0;
        uint32_t layer_count = 1;
        uint8_t format = 0;
        uint8_t dimension = 0;
        bool operator==(const GroupKey& o) const noexcept = default;
    };
    struct GroupKeyHash {
        size_t operator()(const GroupKey& k) const noexcept {
            uint64_t h = (uint64_t{k.layout} << 32) ^ uint64_t{k.a};
            h = (h * 0x9E3779B97F4A7C15ull) ^ ((uint64_t{k.b} << 32) | uint64_t{k.mip});
            h = (h * 0xBF58476D1CE4E5B9ull) ^
                ((uint64_t{k.base_layer} << 24) | (uint64_t{k.layer_count} << 8) | uint64_t{k.format} ^
                 (uint64_t{k.dimension} << 4));
            return static_cast<size_t>(h ^ (h >> 31));
        }
    };
    struct GroupEntry {
        uint32_t group_id = 0;
        uint64_t stamp = 0;
    };

    void evict_buffers_locked(std::vector<uint32_t>* evicted_to_destroy);
    void evict_groups_locked(std::vector<uint32_t>* evicted_to_destroy);

    std::mutex mutex_;
    uint64_t buffer_tick_ = 0;
    uint64_t group_tick_ = 0;
    std::unordered_map<BufferKey, BufferEntry, BufferKeyHash> buffers_;
    std::unordered_map<uint32_t, Pipeline> copy_in_pipelines_;
    std::unordered_map<uint32_t, Pipeline> copy_out_pipelines_;
    std::unordered_map<uint8_t, Pipeline> render_out_pipelines_;
    std::unordered_map<GroupKey, GroupEntry, GroupKeyHash> groups_;
};

}  // namespace playgta6::gpu::atomic_image_redirect
