// Writable storage views bound through a relocation home (#2419): the bridge side, kept out of
// state_bridge.cpp. Planning: storage_home_writeback.h.
#include "gpu/state_bridge.h"

#include <algorithm>

#include "gpu/descriptor_heap.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/storage_home_writeback.h"

namespace playgta6::gpu::bridge {

bool CommandListBridge::emit_home_copies(bool in) {
    const auto& range_of = device_.options().storage_home_range;
    if (!range_of) {
        return false;
    }
    StateBridgeDevice::RoPackCopyPipeline copy_pass{};
    uint32_t params_ring = 0;
    ro_pack_pin_scratch_.clear();
    for (const BoundGroup& b : compute_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.home_writes) {
            home_writeback::Range r;
            r.home_id = w.id;
            r.home_offset = w.offset;
            uint64_t va = 0;
            d3d::GpuVaResolution res{};
            home_writeback::Copy c;
            if (!range_of(w.id, w.offset, &va, &r.size) || !device_.resolve_gpu_va(va, &res) ||
                res.resource_id == 0 || res.offset >= res.resource_size || device_.retired(res.resource_id)) {
                stats_.home_writeback_skipped += in ? 0u : 1u;
                continue;
            }
            r.real_id = res.resource_id;
            r.real_offset = res.offset;
            r.size = std::min(r.size, res.resource_size - res.offset);
            if (home_writeback::plan(r, w.offset, w.bytes, &c) != home_writeback::Outcome::Copied) {
                stats_.home_writeback_skipped += in ? 0u : 1u;
                continue;
            }
            if (copy_pass.pipeline == 0) {
                copy_pass = device_.ro_pack_copy_pipeline(encoder_);
                params_ring = device_.ensure_root_constant_ring(encoder_);
                ro_pack_pin_scratch_.push_back(params_ring);
            }
            ro_pack::CopyOp op{};
            op.src_buffer_id = in ? c.real_id : c.home_id;
            op.src_byte_offset = in ? c.real_offset : c.home_offset;
            op.dst_buffer_id = in ? c.home_id : c.real_id;
            op.dst_byte_offset = in ? c.home_offset : c.real_offset;
            op.word_len = static_cast<uint32_t>(c.bytes / 4u);
            const uint32_t copy_bg = device_.ro_pack_copy_group(copy_pass, params_ring, op.src_buffer_id,
                                                                op.dst_buffer_id, encoder_);
            copy_batch_.add(encoder_, [this](uint32_t bytes) { return allocate_ring(bytes); }, copy_pass.pipeline, params_ring, copy_bg,
                            in ? copy_batch::Kind::HomeIn : copy_batch::Kind::HomeOut, op);
            ro_pack_pin_scratch_.push_back(c.home_id);
            ro_pack_pin_scratch_.push_back(c.real_id);
            ro_pack_pin_scratch_.push_back(copy_bg);
            if (!in) {
                ++stats_.home_writebacks;
                stats_.home_writeback_bytes += c.bytes;
            }
        }
    }
    copy_batch_.flush(encoder_, [this](uint32_t bytes) { return allocate_ring(bytes); });
    if (ro_pack_pin_scratch_.empty()) {
        return false;
    }
    note_recorded_resources(ro_pack_pin_scratch_);
    return true;
}

}  // namespace playgta6::gpu::bridge
