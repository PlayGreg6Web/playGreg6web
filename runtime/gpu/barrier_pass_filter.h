#pragma once

// Attachment- and pass-resource-aware D3D12 ResourceBarrier filtering (#2419, Track B1).
//
// D3D12 titles emit per-resource ResourceBarriers (unrelated streaming/compute buffers, upcoming
// render targets, BEGIN_ONLY split barriers) while a WebGPU render pass is open. This header tracks
// open-pass resources (zero-alloc on the common path) and computes the minimal 100%-lossless
// clear-flush and render-pass-end action.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::barrier_filter {

// Compact inline set of resource ids touched inside the currently open render pass.
class ActivePassResources {
public:
    static constexpr size_t kInlineAttachments = 16;
    static constexpr size_t kInlineResources = 32;

    void clear() noexcept {
        attachment_count_ = 0;
        tex_uav_count_ = 0;
        ro_buf_count_ = 0;
        dyn_heap_active_ = false;
        overflow_tex_uav_.clear();
        overflow_ro_buf_.clear();
        if (overflow_tex_uav_.capacity() > 256u) overflow_tex_uav_.shrink_to_fit();
        if (overflow_ro_buf_.capacity() > 256u) overflow_ro_buf_.shrink_to_fit();
    }

    void add_attachment(uint32_t id) {
        if (id == 0 || has_attachment(id)) return;
        if (attachment_count_ < kInlineAttachments) {
            attachments_[attachment_count_++] = id;
        } else {
            add_bound_texture_or_uav(id);
        }
    }

    void add_bound_texture_or_uav(uint32_t id) {
        if (id == 0 || has_texture_or_uav(id)) return;
        if (tex_uav_count_ < kInlineResources) {
            tex_uav_[tex_uav_count_++] = id;
        } else {
            overflow_tex_uav_.push_back(id);
        }
    }

    void add_bound_ro_buffer(uint32_t id) {
        if (id == 0 || has_ro_buffer(id)) return;
        if (ro_buf_count_ < kInlineResources) {
            ro_buf_[ro_buf_count_++] = id;
        } else {
            overflow_ro_buf_.push_back(id);
        }
    }

    void note_dyn_heap() noexcept { dyn_heap_active_ = true; }
    bool dyn_heap_active() const noexcept { return dyn_heap_active_; }

    bool has_attachment(uint32_t id) const noexcept {
        if (id == 0) return false;
        for (size_t i = 0; i < attachment_count_; ++i) {
            if (attachments_[i] == id) return true;
        }
        return false;
    }

    bool has_texture_or_uav(uint32_t id) const noexcept {
        if (id == 0) return false;
        for (size_t i = 0; i < tex_uav_count_; ++i) {
            if (tex_uav_[i] == id) return true;
        }
        return std::find(overflow_tex_uav_.begin(), overflow_tex_uav_.end(), id) != overflow_tex_uav_.end();
    }

    bool has_ro_buffer(uint32_t id) const noexcept {
        if (id == 0) return false;
        for (size_t i = 0; i < ro_buf_count_; ++i) {
            if (ro_buf_[i] == id) return true;
        }
        return std::find(overflow_ro_buf_.begin(), overflow_ro_buf_.end(), id) != overflow_ro_buf_.end();
    }

private:
    std::array<uint32_t, kInlineAttachments> attachments_{};
    std::array<uint32_t, kInlineResources> tex_uav_{};
    std::array<uint32_t, kInlineResources> ro_buf_{};
    std::vector<uint32_t> overflow_tex_uav_;
    std::vector<uint32_t> overflow_ro_buf_;
    uint8_t attachment_count_ = 0;
    uint8_t tex_uav_count_ = 0;
    uint8_t ro_buf_count_ = 0;
    bool dyn_heap_active_ = false;
};

struct BarrierAction {
    static constexpr size_t kInlineIds = 32;

    bool flush_all_clears = false;
    bool end_render_pass = false;
    std::array<uint32_t, kInlineIds> clear_ids{};
    uint32_t clear_id_count = 0;
    std::vector<uint32_t> clear_ids_overflow;

    bool has_specific_clear_ids() const noexcept { return clear_id_count != 0; }

    void add_clear_id(uint32_t id) {
        if (id == 0 || matches_clear_id(id)) return;
        if (clear_id_count < kInlineIds) {
            clear_ids[clear_id_count++] = id;
        } else {
            clear_ids_overflow.push_back(id);
        }
    }

    bool matches_clear_id(uint32_t id) const noexcept {
        if (id == 0) return false;
        for (uint32_t i = 0; i < clear_id_count; ++i) {
            if (clear_ids[i] == id) return true;
        }
        return std::find(clear_ids_overflow.begin(), clear_ids_overflow.end(), id) != clear_ids_overflow.end();
    }
};

// Computes the minimal 100%-lossless flush/pass-end action for a ResourceBarrier batch.
inline BarrierAction analyze_barriers(uint32_t num_barriers,
                                      const d3d12_state::ResourceBarrier* barriers,
                                      bool pass_open,
                                      const ActivePassResources& active) {
    BarrierAction action{};
    if (num_barriers == 0u || barriers == nullptr) {
        action.flush_all_clears = true;
        action.end_render_pass = pass_open;
        return action;
    }
    auto touches_open_pass = [&](uint32_t id, bool write_or_sync) noexcept -> bool {
        if (!pass_open || id == 0u) return false;
        if (active.dyn_heap_active()) return true;
        if (active.has_attachment(id) || active.has_texture_or_uav(id)) return true;
        return write_or_sync && active.has_ro_buffer(id);
    };
    for (uint32_t i = 0; i < num_barriers; ++i) {
        const d3d12_state::ResourceBarrier& b = barriers[i];
        if ((b.flags & d3d12_state::ResourceBarrierFlags::BeginOnly) != 0u) continue;
        switch (b.type) {
        case d3d12_state::ResourceBarrierType::Transition: {
            if (b.resource_id == 0u) {
                action.flush_all_clears = true;
                action.end_render_pass = pass_open;
                continue;
            }
            const bool involves_write =
                ((b.state_before | b.state_after) & d3d12_state::ResourceStates::WriteMask) != 0u;
            if (touches_open_pass(b.resource_id, involves_write)) action.end_render_pass = true;
            if (!action.flush_all_clears) action.add_clear_id(b.resource_id);
            break;
        }
        case d3d12_state::ResourceBarrierType::Uav:
            if (b.resource_id == 0u) {
                action.flush_all_clears = true;
                action.end_render_pass = pass_open;
                continue;
            }
            if (touches_open_pass(b.resource_id, true)) action.end_render_pass = true;
            if (!action.flush_all_clears) action.add_clear_id(b.resource_id);
            break;
        case d3d12_state::ResourceBarrierType::Aliasing:
            if (b.resource_before == 0u || b.resource_after == 0u) {
                action.flush_all_clears = true;
                action.end_render_pass = pass_open;
                continue;
            }
            if (touches_open_pass(b.resource_before, true) || touches_open_pass(b.resource_after, true)) {
                action.end_render_pass = true;
            }
            if (!action.flush_all_clears) {
                action.add_clear_id(b.resource_before);
                action.add_clear_id(b.resource_after);
            }
            break;
        default:
            action.flush_all_clears = true;
            action.end_render_pass = pass_open;
            break;
        }
    }
    return action;
}

}  // namespace playgta6::gpu::barrier_filter
