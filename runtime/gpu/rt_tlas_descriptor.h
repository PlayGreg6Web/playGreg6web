#pragma once

// Helpers for GFX10.3 / RDNA2 raytracing TLAS BVH descriptors (#2419):
// - Encoding 4-dword BVH descriptors for D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE (11).
// - Identifying inline BVH descriptor words in descriptor-heap memory slots so MemorySlotSource::view
//   relocates them for SRV bindings instead of binding null / zeros.

#include <cstdint>

#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::rt_tlas_descriptor {

// D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE (not listed in descriptor_heap.h ViewDimension).
inline constexpr uint32_t kViewDimensionRaytracingAccelerationStructure = 11u;

// GFX10.3 BVH descriptor resource type (bits 31:28 of dword 3).
inline constexpr uint32_t kBvhDescriptorType = 8u;

// GFX10.3 BVH descriptor word 2 max size field (26 bits: bits 25:0).
inline constexpr uint32_t kBvhMaxSizeWord2 = 0x3ffffffu;

// Returns true when `w` holds a GFX10.3 BVH descriptor with a non-zero 40-bit base address
// (type 8 in dw3[31:28], base256 in dw0 and dw1[7:0]).
bool is_bvh_descriptor_words(const uint32_t w[8]) noexcept;

// Encodes a 32-byte descriptor slot for a TLAS at 40-bit `gpu_va`: 4-dword GFX10.3 BVH descriptor
// in out[0..3] (with box sorting enabled and max 26-bit size in out[2]), zeros in out[4..7].
// Returns false and leaves `out` zeroed if `gpu_va` has a zero 256-byte-aligned 40-bit base.
bool encode_tlas_bvh_words(uint64_t gpu_va, uint32_t out[8]) noexcept;

// Populates an SRV ViewDescriptor pointing at a relocated storage+uniform home holding the raw
// 32-byte BVH descriptor words so BindGroupCache/translate_view and StateBridge bind it non-null.
void fill_relocated_srv_view(uint32_t home_id, uint64_t home_offset, uint32_t slot_bytes,
                             d3d12_state::ViewDescriptor* out) noexcept;

}  // namespace playgta6::gpu::rt_tlas_descriptor
