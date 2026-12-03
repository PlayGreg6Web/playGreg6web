#include "gpu/uav_draw_target.h"

#include "gpu/state_bridge.h"

namespace playgta6::gpu::bridge {

uav_draw_target::Target StateBridgeDevice::acquire_uav_dummy_target(uint32_t width,
                                                                    uint32_t height,
                                                                    CommandEncoder& encoder) {
    return uav_draw_targets_.acquire(
        width, height,
        [&](uint32_t w, uint32_t h) -> std::pair<uint32_t, uint32_t> {
            const uint32_t tex_id = allocate_id();
            if (tex_id == 0) {
                return {0u, 0u};
            }
            const GpuCreateTexture2Payload payload =
                uav_draw_target::make_create_texture_payload(tex_id, w, h);
            emit_device_object(tex_id, encoder, [&](CommandEncoder& dst) {
                dst.emit_pod(GpuOpcode::CreateTexture2, payload);
            });
            ViewRecord record{};
            record.resource_id = tex_id;
            record.texture_id = tex_id;
            record.view = uav_draw_target::make_view_desc();
            record.range = d3d::SubresourceRange{0, 1, 0, 1, 0, d3d::kAllMips};
            record.usage = d3d::ResourceUsage::RenderTarget;
            const uint32_t view_id = intern_view(record);
            return {tex_id, view_id};
        },
        [&](uint32_t evicted_tex_id) {
            retire_views(evicted_tex_id);
            defer_destroy_resource(evicted_tex_id);
        });
}

void StateBridgeDevice::reset_uav_dummy_targets() {
    uav_draw_targets_.reset([&](uint32_t evicted_tex_id) {
        retire_views(evicted_tex_id);
        defer_destroy_resource(evicted_tex_id);
    });
}

void CommandListBridge::sync_uav_dummy_target() {
    if (graphics_pso_ == nullptr) {
        return;
    }
    const bool using_dummy = uav_dummy_target_.view_id != 0;
    if (tracker_.has_bound_attachments() && !using_dummy) {
        return;
    }
    if (uav_draw_target::pso_needs_color_target(graphics_pso_->pso().translation())) {
        if (using_dummy) {
            tracker_.set_render_targets({}, nullptr);
            uav_dummy_target_ = {};
        }
        return;
    }
    const pso::D3D12Viewport* vp = tracker_.has_viewport() ? &tracker_.viewport() : nullptr;
    const uav_draw_target::Extent ext =
        uav_draw_target::compute_extent(vp, device_.options().max_texture_dimension_2d);
    if (using_dummy && uav_dummy_target_.width == ext.width && uav_dummy_target_.height == ext.height &&
        uav_dummy_target_.epoch == device_.uav_dummy_target_epoch()) {
        return;
    }
    const uav_draw_target::Target target = device_.acquire_uav_dummy_target(ext.width, ext.height, encoder_);
    if (target.texture_id == 0 || target.view_id == 0) {
        return;
    }
    note_recorded_resource(target.texture_id);
    uav_dummy_target_ = target;
    const pso::RenderTargetViewInfo rtv =
        uav_draw_target::make_rtv_info(target.view_id, target.width, target.height);
    tracker_.set_render_targets(std::span<const pso::RenderTargetViewInfo>(&rtv, 1), nullptr);
}

}  // namespace playgta6::gpu::bridge
