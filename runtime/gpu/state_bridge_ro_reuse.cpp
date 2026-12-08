// Cached ro_pack sets (#2419): the device's Store of reusable slices, kept out of state_bridge.cpp.
// Design: ro_pack_reuse.h.
#include "gpu/state_bridge.h"

namespace playgta6::gpu::bridge {

bool StateBridgeDevice::ro_pack_reuse_place(const ro_pack::PackPlan& plan, CommandEncoder& encoder,
                                            ro_pack_reuse::Placement* out) {
    thread_local std::vector<uint32_t> key;
    ro_pack_reuse::build_key(plan, &key);
    std::lock_guard lock(ro_reuse_store_.mutex());
    return ro_reuse_store_.place(
        key, plan.total_bytes, ro_reuse_present_.load(std::memory_order_relaxed),
        [this, &encoder]() {
            const uint32_t id = allocate_id();
            emit_device_object(id, encoder, [&](CommandEncoder& dst) {
                dst.create_buffer(id, GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, ro_pack_reuse::kSlabBytes);
            });
            return id;
        },
        out);
}

ro_pack_reuse::StoreStats StateBridgeDevice::ro_pack_reuse_stats() const {
    std::lock_guard lock(ro_reuse_store_.mutex());
    return ro_reuse_store_.stats();
}

}  // namespace playgta6::gpu::bridge
