#pragma once

// GPU-ordered ClearUnorderedAccessViewUint / ClearUnorderedAccessViewFloat for buffers (#2419):
// runs a small compute clear shader over the target storage buffer so GPU-driven indirect args,
// append/consume counters, and tile worklists clear in stream order without CPU/GPU races.

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::uav_clear {

inline constexpr uint32_t kWorkgroupSize = 64u;
inline constexpr uint32_t kMaxClearBindGroups = 512u;
// Cap each dispatch to <= 16,000,000 bytes (4,000,000 words -> 62,500 <= 65,535 workgroups),
// divisible by 16 bytes (4 words) so stride_words in {1, 2, 4} stay phase-aligned across chunks.
inline constexpr uint64_t kMaxChunkBytes = 16000000ull;

struct ClearBufferParams {
    uint32_t dst_word_offset = 0;
    uint32_t word_count = 0;
    uint32_t stride_words = 1;
    uint32_t pad = 0;
    uint32_t v0 = 0;
    uint32_t v1 = 0;
    uint32_t v2 = 0;
    uint32_t v3 = 0;
};
static_assert(sizeof(ClearBufferParams) == 32u);

inline const char* clear_buffer_shader_wgsl() noexcept {
    return R"(struct ClearParams {
    dst_word_offset: u32,
    word_count: u32,
    stride_words: u32,
    _pad: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
};
@group(0) @binding(0) var<uniform> p: ClearParams;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.word_count) {
        return;
    }
    var val = p.v0;
    if (p.stride_words > 1u) {
        let lane = i % p.stride_words;
        if (lane == 1u) {
            val = p.v1;
        } else if (lane == 2u) {
            val = p.v2;
        } else if (lane == 3u) {
            val = p.v3;
        }
    }
    dst[p.dst_word_offset + i] = val;
}
)";
}

struct DeviceState {
    struct Entry {
        uint32_t id = 0;
        uint64_t tick = 0;
    };

    uint32_t group_layout = 0;
    uint32_t pipeline = 0;
    std::unordered_map<uint32_t, Entry> groups;
    std::deque<std::pair<uint64_t, uint32_t>> lru;
    uint64_t tick = 0;

    template <typename Pred>
    void retire(const Pred& gone, std::vector<uint32_t>* stale) {
        for (auto it = groups.begin(); it != groups.end();) {
            if (gone(it->first)) {
                stale->push_back(it->second.id);
                it = groups.erase(it);
            } else {
                ++it;
            }
        }
    }
};

struct BufferClearRange {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t stride_words = 1;
};

inline BufferClearRange resolve_buffer_clear_range(const d3d12_state::DescriptorHeapRegistry& heaps,
                                                   const d3d12_state::DescriptorSlotSource* slot_source,
                                                   uint64_t cpu_handle,
                                                   uint32_t resource_id,
                                                   uint64_t resource_width) {
    BufferClearRange out{};
    out.bytes = resource_width & ~uint64_t{3u};
    d3d12_state::ResolvedDescriptor rd{};
    if (cpu_handle == 0 ||
        heaps.resolve_cpu(d3d12_state::CpuDescriptorHandle{cpu_handle}, &rd) != d3d12_state::Status::Ok ||
        rd.heap == nullptr) {
        return out;
    }
    const d3d12_state::ViewDescriptor* vd = rd.heap->view(rd.index);
    d3d12_state::ViewDescriptor mem_vd{};
    if ((vd == nullptr || vd->resource_id == 0) && slot_source != nullptr) {
        mem_vd = slot_source->view(*rd.heap, rd.index, d3d12_state::DescriptorRangeType::Uav);
        vd = &mem_vd;
    }
    if (vd != nullptr && vd->resource_id == resource_id && vd->dimension == d3d12_state::ViewDimension::Buffer) {
        const uint64_t elem_sz = vd->structure_byte_stride != 0 ? vd->structure_byte_stride : 4u;
        const uint64_t view_off = vd->first_element_or_address * elem_sz;
        const uint64_t view_sz = vd->num_elements_or_size != 0 ? vd->num_elements_or_size * elem_sz : 0u;
        if ((view_off & 3u) == 0 && (view_sz & 3u) == 0 && view_off < resource_width && view_sz != 0) {
            out.offset = view_off;
            out.bytes = std::min(view_sz, (resource_width - view_off) & ~uint64_t{3u});
            if (elem_sz == 8u) {
                out.stride_words = 2u;
            } else if (elem_sz == 16u) {
                out.stride_words = 4u;
            }
        }
    }
    return out;
}

}  // namespace playgta6::gpu::uav_clear
