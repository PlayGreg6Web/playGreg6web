#pragma once

#include <algorithm>
#include <cstdint>

#include "gpu/descriptor_heap.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu::bridge {

// 256 KiB-aligned 512 KiB slab sharing for raw Xbox GPU-visible root SRV/UAV addresses (e.g.
// streamed mesh geometry arenas). Any 256B-aligned root VA in [slab_base, slab_base + 256 KiB)
// shares a single 512 KiB storage home (guarantees >= 256 KiB remaining from raw_va and 256B
// WebGPU offset alignment), avoiding per-drawable duplicate copies and keeping VRAM bounded.
inline constexpr uint64_t kRawRootSlabAlign = uint64_t{256u} << 10;
inline constexpr uint64_t kRawRootSlabBytes = uint64_t{512u} << 10;
inline constexpr uint64_t kMaxRootStorageRelocBytes = uint64_t{256u} << 10;

struct RawRootStorageBinding {
    uint32_t buffer_id = 0;
    uint64_t bind_offset = 0;
    uint64_t bind_size = 0;
    uint64_t reloc_va = 0;
    uint64_t reloc_size = 0;
    uint64_t reloc_offset = 0;
    bool used_slab = false;
};

inline bool try_relocate_raw_root_storage(uint64_t raw_va,
                                          const BridgeOptions& options,
                                          RawRootStorageBinding* out) {
    if (raw_va == 0 || out == nullptr || !options.relocate_storage) {
        return false;
    }
    if ((raw_va & (kUniformOffsetAlignment - 1u)) == 0) {
        const uint64_t slab_base = raw_va & ~(kRawRootSlabAlign - 1u);
        const uint64_t rel = raw_va - slab_base;
        uint32_t id = 0;
        uint64_t slab_off = 0;
        if (options.relocate_storage(slab_base, kRawRootSlabBytes, &id, &slab_off)) {
            out->buffer_id = id;
            out->bind_offset = slab_off + rel;
            out->bind_size = kRawRootSlabBytes - rel;
            out->reloc_va = slab_base;
            out->reloc_size = kRawRootSlabBytes;
            out->reloc_offset = slab_off;
            out->used_slab = true;
            return true;
        }
    }
    uint32_t id = 0;
    uint64_t offset = 0;
    if (options.relocate_storage(raw_va, kMaxRootStorageRelocBytes, &id, &offset)) {
        out->buffer_id = id;
        out->bind_offset = offset;
        out->bind_size = kMaxRootStorageRelocBytes;
        out->reloc_va = raw_va;
        out->reloc_size = kMaxRootStorageRelocBytes;
        out->reloc_offset = offset;
        out->used_slab = false;
        return true;
    }
    return false;
}

// Relocate an unresolved raw GPU VA carried by a PlanSource::RootDescriptor entry (e.kind == Null,
// e.offset == arg.gpu_address) into a 256-byte-aligned uniform or storage home. Returns true when
// `out` was populated with a live relocated buffer binding.
template <typename OnRelocated>
bool try_relocate_raw_root_descriptor(const d3d::BindGroupEntry& e,
                                      const GpuBindGroupLayoutEntry& layout,
                                      const BridgeOptions& options,
                                      GpuBindGroupEntry2* out,
                                      OnRelocated&& on_relocated) {
    if (e.offset == 0 || out == nullptr ||
        layout.type != static_cast<uint8_t>(GpuBindingLayoutType::Buffer)) {
        return false;
    }
    const uint64_t raw_va = e.offset;
    const bool uniform_layout = layout.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    if (uniform_layout) {
        const auto align_up_u64 = [](uint64_t v, uint64_t a) noexcept -> uint64_t {
            return (v + a - 1u) & ~(a - 1u);
        };
        const uint64_t block = layout.min_binding_size != 0
                                   ? align_up_u64(layout.min_binding_size, 16u)
                                   : kMaxUniformBindingSize;
        const uint64_t view_bytes = std::min<uint64_t>(block, kMaxUniformBindingSize);
        const uint64_t home = std::max<uint64_t>(view_bytes, layout.min_binding_size);
        uint32_t id = 0;
        uint64_t offset = 0;
        if (options.relocate_uniform && options.relocate_uniform(raw_va, view_bytes, home, &id, &offset)) {
            out->resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            out->resource_id = id;
            out->offset = offset;
            out->size = align_up_u64(home, kUniformOffsetAlignment);
            on_relocated(false, raw_va, view_bytes, home, id, offset);
            return true;
        }
        return false;
    }
    RawRootStorageBinding sb{};
    if (try_relocate_raw_root_storage(raw_va, options, &sb)) {
        out->resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        out->resource_id = sb.buffer_id;
        out->offset = sb.bind_offset;
        out->size = sb.bind_size;
        on_relocated(true, sb.reloc_va, sb.reloc_size, 0, sb.buffer_id, sb.reloc_offset);
        return true;
    }
    return false;
}

}  // namespace playgta6::gpu::bridge
