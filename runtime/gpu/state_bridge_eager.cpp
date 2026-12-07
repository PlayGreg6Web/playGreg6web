// Eager PSO compile (eager_pso.h): the pipeline of a PSO is created when the title creates the PSO, not at
// its first draw / dispatch.

#include <cstring>
#include <functional>
#include <mutex>

#include "gpu/eager_pso.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu::bridge {

// Same packets as the first draw (CommandListBridge::drain_events, SetPipeline), submitted at once. Held
// under the prewarm hand-off lock with prewarm_sync_ on, so a concurrent draw of another PSO that resolves
// the same pipeline (created = false) waits in note_pipeline_reached until the packets are submitted.
void StateBridgeDevice::emit_eager_pipeline(GraphicsPipelineState& s,
                                            const std::function<void(CommandEncoder&)>& submit) {
    if ((s.diagnostics_ & BridgeDiag::UnknownShaderModule) != 0 || s.vs_module_id_ == 0 || s.layout_ == nullptr) {
        eager_pso::note_skipped();
        return;
    }
    // At the cap nothing is resolved: the pipeline stays unknown to the cache, the first draw creates it.
    if (!eager_pso::try_reserve()) {
        return;
    }
    const pso::PipelineVariantState variant = eager_pso::predicted_variant(s.pso_.translation());
    prewarm_sync_.store(true, std::memory_order_release);
    pso::GraphicsPipelineKey key{};
    {
        std::lock_guard prewarm_lock(prewarm_mutex_);
        const pso::PipelineResolution r = s.pso_.resolve(*pipeline_cache_, variant);
        if (!r.usable()) {
            eager_pso::release();
            eager_pso::note_skipped();
            return;
        }
        s.eager_.set(r.pipeline_id, r.key, r.created);
        if (!r.created) {
            eager_pso::release();
            eager_pso::note_shared();
            return;
        }
        key = *r.key;
        CommandEncoder enc;
        ensure_layout_emitted_impl(s.layout_, enc, false);
        GpuCreateRenderPipeline2Payload payload{};
        payload.id = r.pipeline_id;
        payload.vs_module_id = s.vs_module_id_;
        payload.fs_module_id = s.fs_module_id_;
        payload.pipeline_layout_id = s.layout_->id;
        std::memcpy(&payload.key, &key, sizeof(payload.key));
        sanitize_render_pipeline_key(&payload.key, options_.features);
        enc.emit_pod(GpuOpcode::CreateRenderPipeline2, payload);
        submit(enc);
    }
    eager_pso::note_emitted(false);
    record_graphics_pipeline(key, s.vs_module_id_, s.fs_module_id_, s.layout_);
}

// The compute key is complete at creation: the first dispatch's claim_compute_creation finds it emitted.
void StateBridgeDevice::emit_eager_pipeline(ComputePipelineState& s,
                                            const std::function<void(CommandEncoder&)>& submit) {
    if ((s.diagnostics_ & BridgeDiag::UnknownShaderModule) != 0 || s.pipeline_id_ == 0) {
        eager_pso::note_skipped();
        return;
    }
    if (!eager_pso::try_reserve()) {
        return;
    }
    prewarm_sync_.store(true, std::memory_order_release);
    {
        std::lock_guard prewarm_lock(prewarm_mutex_);
        {
            std::lock_guard lock(objects_mutex_);
            if (!emitted_compute_.insert(s.pipeline_id_).second) {
                s.eager_.set(s.pipeline_id_, nullptr, false);
                eager_pso::release();
                eager_pso::note_shared();
                return;
            }
        }
        s.eager_.set(s.pipeline_id_, nullptr, true);
        CommandEncoder enc;
        GpuCreateComputePipeline2Payload payload{};
        payload.id = s.pipeline_id_;
        payload.cs_module_id = s.cs_module_id_;
        if (s.layout_ != nullptr) {
            ensure_layout_emitted_impl(s.layout_, enc, false);
            payload.pipeline_layout_id = s.layout_->id;
        }
        std::memcpy(&payload.key, &s.key_, sizeof(payload.key));
        enc.emit_packet(GpuOpcode::CreateComputePipeline2, &payload, sizeof(payload));
        submit(enc);
    }
    eager_pso::note_emitted(true);
    record_compute_pipeline(s.key_, s.cs_module_id_, s.layout_);
}

}  // namespace playgta6::gpu::bridge
