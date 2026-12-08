// GPU-ordered ClearUnorderedAccessView buffer clear pass (#2419), kept out of state_bridge.cpp.
#include "gpu/state_bridge.h"
#include "gpu/uav_clear_bridge.h"
#include "gpu/ring_packet_stats.h"

#include <algorithm>
#include <span>

namespace playgta6::gpu::bridge {

StateBridgeDevice::RoPackCopyPipeline StateBridgeDevice::uav_clear_pipeline(CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    if (!uav_clear_) {
        uav_clear_ = std::make_unique<uav_clear::DeviceState>();
    }
    uav_clear::DeviceState& st = *uav_clear_;
    if (st.pipeline == 0) {
        GpuBindGroupLayoutEntry entries[2] = {};
        entries[0].binding = 0;
        entries[0].visibility = GpuShaderStageBits::Compute;
        entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entries[0].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        entries[0].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
        entries[0].min_binding_size = sizeof(uav_clear::ClearBufferParams);

        entries[1].binding = 1;
        entries[1].visibility = GpuShaderStageBits::Compute;
        entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entries[1].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);

        st.group_layout = allocate_id();
        emit_device_object(st.group_layout, encoder, [&](CommandEncoder& dst) {
            GpuCreateBindGroupLayoutPayload layout{};
            layout.id = st.group_layout;
            layout.entry_count = 2;
            dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        });
        st.pipeline = allocate_id();
        emit_device_object(st.pipeline, encoder, [&](CommandEncoder& dst) {
            const uint32_t module = allocate_id();
            dst.create_shader_module(module, GpuShaderStage::Compute, uav_clear::clear_buffer_shader_wgsl());
            GpuCreatePipelineLayoutPayload pl{};
            pl.id = allocate_id();
            pl.bind_group_layout_count = 1;
            dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &st.group_layout, sizeof(uint32_t));
            GpuCreateComputePipeline2Payload cp{};
            cp.id = st.pipeline;
            cp.cs_module_id = module;
            cp.pipeline_layout_id = pl.id;
            dst.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
            ring_packets::register_pipeline_source(cp.id, ring_packets::DispatchSource::UavClear);
        });
    }
    return RoPackCopyPipeline{st.group_layout, st.pipeline};
}

uint32_t StateBridgeDevice::uav_clear_group(const RoPackCopyPipeline& pass, uint32_t params_ring, uint32_t dst_buffer,
                                            CommandEncoder& encoder) {
    uint32_t id = 0;
    std::vector<uint32_t> evicted;
    {
        std::lock_guard lock(objects_mutex_);
        if (!uav_clear_) {
            uav_clear_ = std::make_unique<uav_clear::DeviceState>();
        }
        uav_clear::DeviceState& st = *uav_clear_;
        uav_clear::DeviceState::Entry& slot = st.groups[dst_buffer];
        if (slot.id == 0) {
            slot.id = allocate_id();
            GpuBindGroupEntry2 e[2] = {};
            e[0].binding = 0;
            e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            e[0].resource_id = params_ring;
            e[0].offset = 0;
            e[0].size = sizeof(uav_clear::ClearBufferParams);

            e[1].binding = 1;
            e[1].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
            e[1].resource_id = dst_buffer;
            e[1].offset = 0;
            e[1].size = 0;

            GpuCreateBindGroup2Payload g{};
            g.id = slot.id;
            g.layout_id = pass.group_layout;
            g.entry_count = 2;
            emit_device_object(slot.id, encoder, [&](CommandEncoder& dst) {
                dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
            });
        }
        id = slot.id;
        slot.tick = ++st.tick;
        st.lru.emplace_back(slot.tick, dst_buffer);
        while (st.groups.size() > uav_clear::kMaxClearBindGroups && !st.lru.empty()) {
            const auto [entry_tick, victim_key] = st.lru.front();
            st.lru.pop_front();
            const auto vit = st.groups.find(victim_key);
            if (vit == st.groups.end() || vit->second.tick != entry_tick || victim_key == dst_buffer) {
                continue;
            }
            if (vit->second.id != 0) {
                evicted.push_back(vit->second.id);
            }
            st.groups.erase(vit);
        }
    }
    for (const uint32_t old_id : evicted) {
        defer_destroy_resource(old_id);
    }
    return id;
}

bool CommandListBridge::ClearBuffer(uint32_t dst_id, uint64_t dst_offset, uint64_t bytes, const uint32_t values[4],
                                    uint32_t stride_words) {
    if (!writable() || dst_id == 0 || bytes == 0 || values == nullptr ||
        (dst_offset & 3u) != 0 || (bytes & 3u) != 0 || device_.retired(dst_id)) {
        return false;
    }
    const uint64_t dst_alloc = device_.buffer_allocated_size(dst_id);
    if (dst_alloc != 0 && (dst_offset >= dst_alloc || bytes > dst_alloc - dst_offset)) {
        return false;
    }
    if (stride_words != 1u && stride_words != 2u && stride_words != 4u) {
        stride_words = 1u;
    }
    clamp_batch_.close();
    dispatch_clamp_batch_.close();
    tracker_.flush_pending_clears();
    tracker_.end_render_pass();
    drain_events();

    const StateBridgeDevice::RoPackCopyPipeline pass = device_.uav_clear_pipeline(encoder_);
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t clear_bg = device_.uav_clear_group(pass, params_ring, dst_id, encoder_);

    uint64_t cleared = 0;
    while (cleared < bytes) {
        const uint64_t chunk = std::min(bytes - cleared, uav_clear::kMaxChunkBytes);
        const uint32_t chunk_words = static_cast<uint32_t>(chunk / 4u);
        uav_clear::ClearBufferParams params{};
        params.dst_word_offset = static_cast<uint32_t>((dst_offset + cleared) / 4u);
        params.word_count = chunk_words;
        params.stride_words = stride_words;
        params.v0 = values[0];
        params.v1 = values[1];
        params.v2 = values[2];
        params.v3 = values[3];

        const uint32_t params_offset = allocate_ring(sizeof(params));
        encoder_.write_buffer(params_ring, params_offset, &params, sizeof(params));
        encoder_.set_compute_pipeline(pass.pipeline);
        const GpuSetBindGroup2Payload set{0u, clear_bg, 1u, 0u};
        encoder_.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set), &params_offset, sizeof(params_offset));
        const uint32_t groups = (chunk_words + uav_clear::kWorkgroupSize - 1u) / uav_clear::kWorkgroupSize;
        encoder_.dispatch_compute(groups, 1u, 1u);
        cleared += chunk;
    }
    compute_pipeline_bound_ = 0;
    compute_groups_.clear();
    compute_pass_valid_ = false;
    const uint32_t pins[3] = {params_ring, dst_id, clear_bg};
    note_recorded_resources(std::span<const uint32_t>(pins, 3));
    return true;
}

}  // namespace playgta6::gpu::bridge
