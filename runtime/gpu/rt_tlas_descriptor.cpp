#include "gpu/rt_tlas_descriptor.h"

#include <cstring>

#include "gpu/rt_bvh.h"

namespace playgta6::gpu::rt_tlas_descriptor {

bool is_bvh_descriptor_words(const uint32_t w[8]) noexcept {
    if (w == nullptr) {
        return false;
    }
    return (w[3] >> 28) == kBvhDescriptorType && (w[0] | (w[1] & 0xffu)) != 0u;
}

bool encode_tlas_bvh_words(uint64_t gpu_va, uint32_t out[8]) noexcept {
    if (out == nullptr) {
        return false;
    }
    std::memset(out, 0, 8u * sizeof(uint32_t));
    if (gpu_va == 0 || ((gpu_va & rt_bvh::kAddressMask) >> 8) == 0) {
        return false;
    }
    rt_bvh::make_bvh_desc(gpu_va, /*sort_boxes=*/true, out);
    out[2] = kBvhMaxSizeWord2;
    return true;
}

void fill_relocated_srv_view(uint32_t home_id, uint64_t home_offset, uint32_t slot_bytes,
                             d3d12_state::ViewDescriptor* out) noexcept {
    if (out == nullptr) {
        return;
    }
    *out = d3d12_state::ViewDescriptor{};
    out->kind = d3d12_state::DescriptorKind::Srv;
    out->dimension = static_cast<uint8_t>(d3d12_state::ViewDimension::Buffer);
    out->resource_id = home_id;
    out->structure_byte_stride = 1u;
    out->first_element_or_address = home_offset;
    out->num_elements_or_size = slot_bytes;
}

}  // namespace playgta6::gpu::rt_tlas_descriptor
