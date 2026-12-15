#pragma once

// Internal helpers shared between runtime/gpu/state_bridge.cpp and
// runtime/gpu/state_bridge_mesh_indirect.cpp for G66 mesh pipeline layout validation
// and compute-pass redirect/home-copy rebinding (#2419).

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/int_storage_redirect.h"
#include "gpu/rt_residency.h"

namespace playgta6::gpu::bridge {

class StateBridgeDevice;

// Populates RT residency dispatch inputs from compute root arguments, including SM 6.6 implicit
// ResourceDescriptorHeap SGPRs (`CbvSrvUavHeapDirectlyIndexed`) and live BVH-builder TLAS VAs.
void populate_rt_dispatch_inputs(const d3d12_state::RootArgumentState& root_args,
                                 d3d12_state::BindPoint bind_point,
                                 const StateBridgeDevice& device,
                                 rt_residency::DispatchInputs* out);

// A mesh base layout may declare groups 0..2 (user-owned) plus optionally a runtime-owned
// group 3 (`ro_pack` b5, `st_spill` b6, `rt_arena` b16..21, `dyn_heap` b24..26), all of which
// are disjoint from `ms_out` at `@group(3) @binding(0)`. User-owned group 3 is rejected.
inline constexpr bool is_valid_mesh_base_group_count(size_t group_count,
                                                     uint32_t mesh_output_group,
                                                     bool group3_runtime_owned) noexcept {
    if (group_count <= mesh_output_group) {
        return true;
    }
    return group_count == static_cast<size_t>(mesh_output_group) + 1u && group3_runtime_owned;
}

template <typename BoundGroups, typename RedirectMap, typename RedirectVec>
void collect_active_compute_redirects(const BoundGroups& compute_groups,
                                      const RedirectMap& redirects,
                                      RedirectVec* active) {
    active->clear();
    if (redirects.empty()) {
        return;
    }
    for (const auto& b : compute_groups) {
        if (const auto it = redirects.find(b.bind_group_id); it != redirects.end()) {
            active->insert(active->end(), it->second.begin(), it->second.end());
        }
    }
}

template <typename BoundGroups>
void rebind_compute_pipeline_and_groups(CommandEncoder& encoder,
                                        uint32_t pipeline_id,
                                        const BoundGroups& compute_groups) {
    encoder.set_compute_pipeline(pipeline_id);
    for (size_t g = 0; g < compute_groups.size(); ++g) {
        const auto& b = compute_groups[g];
        if (b.bind_group_id == 0) {
            continue;
        }
        const GpuSetBindGroup2Payload header{static_cast<uint32_t>(g), b.bind_group_id, b.offsets_size(), 0u};
        if (b.offsets_size() == 0) {
            encoder.emit_pod(GpuOpcode::SetBindGroup2, header);
        } else {
            encoder.emit_pod_with_tail(GpuOpcode::SetBindGroup2, header, b.offsets_data(),
                                       static_cast<uint32_t>(b.offsets_size() * sizeof(uint32_t)));
        }
    }
}

// After rebind_compute_pipeline_and_groups: true when a group of the stage's layout that the bridge binds
// (not runtime-owned) has no bound record (its bind group was retired while the helper dispatches were
// recorded, which drops the record). The rebind left that slot as the helpers set it (group 0 is
// theirs), so the stage's groups have to be applied again.
template <typename BoundGroups, typename LayoutGroups>
bool compute_groups_need_rebuild(const BoundGroups& compute_groups, const LayoutGroups& layout_groups) {
    for (size_t g = 0; g < layout_groups.size(); ++g) {
        if (layout_groups[g] != nullptr && layout_groups[g]->runtime_owned) {
            continue;
        }
        if (g >= compute_groups.size() || compute_groups[g].bind_group_id == 0) {
            return true;
        }
    }
    return false;
}

template <typename BoundGroups, typename WrittenVec>
void record_compute_written_textures(const BoundGroups& compute_groups, WrittenVec* dispatch_written) {
    for (const auto& b : compute_groups) {
        for (const auto& w : b.written) {
            if (dispatch_written->size() < 64 &&
                std::find(dispatch_written->begin(), dispatch_written->end(), w) == dispatch_written->end()) {
                dispatch_written->push_back(w);
            }
        }
    }
}

template <typename RedirectVec, typename StencilInFn, typename DepthInFn, typename ConvInFn>
bool emit_compute_redirects_in(const RedirectVec& active,
                               bool copy_in_write_only,
                               StencilInFn&& emit_stencil_in,
                               DepthInFn&& emit_depth_in,
                               ConvInFn&& emit_conv_in) {
    bool copied_in = false;
    for (const auto& r : active) {
        if (r.depth_twin) {
            // Backlog 35: the twin must hold the depth plane (unwritten texels survive the copy
            // back), whatever the stage's access; only while it may differ.
            copied_in |= r.stencil_twin ? emit_stencil_in(r) : emit_depth_in(r);
        } else if (copy_in_write_only || r.access != static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly) ||
                   is_int_format(r.format)) {
            emit_conv_in(r);  // real texture -> intermediate
            copied_in = true;
        }
    }
    return copied_in;
}

template <typename RedirectVec, typename StencilOutFn, typename DepthOutFn, typename ConvOutFn>
void emit_compute_redirects_out(const RedirectVec& active,
                                StencilOutFn&& emit_stencil_out,
                                DepthOutFn&& emit_depth_out,
                                ConvOutFn&& emit_conv_out) {
    for (const auto& r : active) {
        if (r.access != static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly)) {
            if (r.depth_twin && r.stencil_twin) {
                emit_stencil_out(r);
            } else if (r.depth_twin) {
                emit_depth_out(r);
            } else {
                emit_conv_out(r);
            }
        }
    }
}

}  // namespace playgta6::gpu::bridge
