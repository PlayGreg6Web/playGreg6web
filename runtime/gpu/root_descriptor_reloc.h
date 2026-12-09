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

// ROADMAP N2 (#3380): a mesh stage reads its raw root SRVs (d3d::ShaderBinding::root_len_phase) past
// the view's word phase, which it takes from the low 6 bits of the bound word count
// (shaders/src/binding_pack_root_phase.rs). Such a view is bound from the 256-byte aligned address
// below the VA, with a byte size that is the phase (mod 256), so VAs that are only 4-byte aligned
// share a window instead of each getting a copy. A view bound with a multiple of 256 bytes has
// phase 0 and reads as before.
inline constexpr uint64_t kRootPhaseAlign = 256;
inline constexpr uint64_t kMaxRootPhaseViewBytes = uint64_t{128u} << 20;  // WebGPU maxStorageBufferBindingSize

// Byte size of a phase-encoded view over `avail` bytes from the aligned address: the largest size
// <= min(avail, kMaxRootPhaseViewBytes) that is `phase` (mod 256) and leaves at least 256 bytes past
// the phase; 0 when there is no such size or the phase is not a whole number of words.
inline uint64_t root_phase_view_size(uint64_t avail, uint64_t phase) noexcept {
    const uint64_t cap = std::min(avail, kMaxRootPhaseViewBytes);
    if (phase >= kRootPhaseAlign || (phase & 3u) != 0 || cap < phase + kRootPhaseAlign) {
        return 0;
    }
    return ((cap - phase) & ~(kRootPhaseAlign - 1u)) + phase;
}

// A mesh stage reads its raw root SRVs (vertex pools of the streamed geometry arena) at the root VA
// plus a per-draw offset, far past a 512 KiB slab: reads past the view were clamped to its last word,
// collapsing most of a meshlet's vertices onto one point. A phase-encoded binding (only mesh stages have
// them) gets a 16 MiB-aligned 32 MiB region instead, so every VA in the region reaches at least 16 MiB
// and all of them share one home, kept in sync page by page (gpu/storage_sparse_sync.h). The device
// keeps at most Device::kRawRootWideBudgetBytes of such regions and refuses a new one while all of them
// are in use; the binding then takes a 512 KiB slab as before (a 3D frame touches ~100 regions of the
// streamed geometry arena, more than fit in VRAM: evicting in-use regions re-uploaded GBs per frame).
inline constexpr uint64_t kRawRootWideAlign = uint64_t{16u} << 20;
inline constexpr uint64_t kRawRootWideBytes = uint64_t{32u} << 20;

struct RawRootStorageBinding {
    uint32_t buffer_id = 0;
    uint64_t bind_offset = 0;
    uint64_t bind_size = 0;
    uint64_t reloc_va = 0;
    uint64_t reloc_size = 0;
    uint64_t reloc_offset = 0;
    bool used_slab = false;
};

// `len_phase`: the binding is read past its word phase (root_phase_view_size), so a VA that is only
// 4-byte aligned can share the slab too, and the slab is a wide region (kRawRootWideBytes) while the
// device's wide budget has room.
inline bool try_relocate_raw_root_storage(uint64_t raw_va,
                                          const BridgeOptions& options,
                                          RawRootStorageBinding* out,
                                          bool len_phase = false) {
    if (raw_va == 0 || out == nullptr || !options.relocate_storage) {
        return false;
    }
    const uint64_t phase = len_phase && (raw_va & 3u) == 0 ? raw_va & (kRootPhaseAlign - 1u) : 0;
    if (((raw_va - phase) & (kUniformOffsetAlignment - 1u)) == 0) {
        // A phase-encoded binding tries the wide region first, then the slab (wide budget full).
        for (int wide = len_phase ? 1 : 0; wide >= 0; --wide) {
            const uint64_t align = wide ? kRawRootWideAlign : kRawRootSlabAlign;
            const uint64_t bytes = wide ? kRawRootWideBytes : kRawRootSlabBytes;
            const uint64_t slab_base = raw_va & ~(align - 1u);
            const uint64_t rel = raw_va - phase - slab_base;
            uint32_t id = 0;
            uint64_t slab_off = 0;
            const uint64_t bind_size = len_phase ? root_phase_view_size(bytes - rel, phase) : bytes - rel;
            if (bind_size != 0 && options.relocate_storage(slab_base, bytes, &id, &slab_off)) {
                out->buffer_id = id;
                out->bind_offset = slab_off + rel;
                out->bind_size = bind_size;
                out->reloc_va = slab_base;
                out->reloc_size = bytes;
                out->reloc_offset = slab_off;
                out->used_slab = true;
                return true;
            }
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
