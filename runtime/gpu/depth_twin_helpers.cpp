// Depth/stencil twin synchronization helpers on CommandListBridge (#2419).
//
// Keeps guest command-list depth copies, resolves, and clears unified with
// `CommandListBridge::depth_twin_` / `stencil_twin_` without growing state_bridge.cpp.
#include "gpu/depth_twin_helpers.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu::bridge {

void CommandListBridge::note_depth_written(uint32_t texture_id, uint32_t base_mip, uint32_t mips,
                                           uint32_t base_layer, uint32_t layers, bool include_stencil) {
    if (texture_id == 0u) {
        return;
    }
    depth_twin_.note_depth_written(texture_id, base_mip, mips, base_layer, layers);
    if (include_stencil) {
        stencil_twin_.note_depth_written(texture_id, base_mip, mips, base_layer, layers);
    }
}

void CommandListBridge::note_depth_cleared(uint32_t texture_id, uint32_t clear_flags, uint32_t base_mip,
                                           uint32_t mips, uint32_t base_layer, uint32_t layers,
                                           bool full_subresource) {
    if (texture_id == 0u) {
        return;
    }
    if ((clear_flags & DepthTwinTracker::kClearFlagDepth) != 0u) {
        depth_twin_.note_depth_cleared(texture_id, clear_flags, base_mip, mips, base_layer, layers,
                                       full_subresource);
    }
    if ((clear_flags & DepthTwinTracker::kClearFlagStencil) != 0u) {
        // DepthTwinTracker::note_depth_cleared gates on kClearFlagDepth for its own tracked plane.
        stencil_twin_.note_depth_cleared(texture_id, DepthTwinTracker::kClearFlagDepth, base_mip, mips,
                                         base_layer, layers, full_subresource);
    }
}

void CommandListBridge::flush_depth_and_stencil_twins(uint32_t texture_id) {
    if (texture_id == 0u || !writable()) {
        return;
    }
    const bool need_depth = !depth_twin_flush_.empty() && depth_twin_.has_pending_out(texture_id);
    const bool need_stencil = !stencil_twin_flush_.empty() && stencil_twin_.has_pending_out(texture_id);
    if (!need_depth && !need_stencil) {
        return;
    }
    tracker_.flush_pending_clears();
    tracker_.end_render_pass();
    drain_events();
    if (need_depth) {
        flush_depth_twin(texture_id);
    }
    if (need_stencil) {
        flush_stencil_twin(texture_id);
    }
}

}  // namespace playgta6::gpu::bridge
