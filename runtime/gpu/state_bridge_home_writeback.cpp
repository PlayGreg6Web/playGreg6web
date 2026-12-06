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
    auto copy_entry = [&](const BoundGroup::WrittenBuffer& w, bool record_writeback) {
        home_writeback::Range r;
        r.home_id = w.id;
        r.home_offset = w.offset;
        uint64_t va = 0;
        d3d::GpuVaResolution res{};
        home_writeback::Copy c;
        if (!range_of(w.id, w.offset, &va, &r.size) || !device_.resolve_gpu_va(va, &res) ||
            res.resource_id == 0 || res.offset >= res.resource_size || device_.retired(res.resource_id)) {
            stats_.home_writeback_skipped += record_writeback ? 1u : 0u;
            return;
        }
        r.real_id = res.resource_id;
        r.real_offset = res.offset;
        r.size = std::min(r.size, res.resource_size - res.offset);
        if (home_writeback::plan(r, w.offset, w.bytes, &c) != home_writeback::Outcome::Copied) {
            stats_.home_writeback_skipped += record_writeback ? 1u : 0u;
            return;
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
        copy_params_.emit(encoder_, [this](uint32_t bytes) { return allocate_ring(bytes); }, copy_pass.pipeline,
                          copy_bg, params_ring, op);
        ro_pack_pin_scratch_.push_back(c.home_id);
        ro_pack_pin_scratch_.push_back(c.real_id);
        ro_pack_pin_scratch_.push_back(copy_bg);
        if (record_writeback) {
            ++stats_.home_writebacks;
            stats_.home_writeback_bytes += c.bytes;
        }
    };
    for (const BoundGroup& b : compute_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.home_writes) {
            copy_entry(w, !in);
        }
        if (in) {
            for (const BoundGroup::WrittenBuffer& r : b.home_reads) {
                copy_entry(r, false);
            }
        }
    }
    if (ro_pack_pin_scratch_.empty()) {
        return false;
    }
    note_recorded_resources(ro_pack_pin_scratch_);
    return true;
}

bool CommandListBridge::CopyBuffer(uint32_t dst_id, uint64_t dst_offset, uint32_t src_id, uint64_t src_offset,
                                   uint64_t bytes) {
    if (!writable() || dst_id == 0 || src_id == 0 || bytes == 0 ||
        (dst_offset & 3u) != 0 || (src_offset & 3u) != 0 || (bytes & 3u) != 0 ||
        device_.retired(dst_id) || device_.retired(src_id)) {
        return false;
    }
    const uint64_t src_alloc = device_.buffer_allocated_size(src_id);
    const uint64_t dst_alloc = device_.buffer_allocated_size(dst_id);
    if ((src_alloc != 0 && (src_offset >= src_alloc || bytes > src_alloc - src_offset)) ||
        (dst_alloc != 0 && (dst_offset >= dst_alloc || bytes > dst_alloc - dst_offset))) {
        return false;
    }
    clamp_batch_.close();
    tracker_.flush_pending_clears();
    tracker_.end_render_pass();
    drain_events();

    const StateBridgeDevice::RoPackCopyPipeline copy_pass = device_.ro_pack_copy_pipeline(encoder_);
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t copy_bg = device_.ro_pack_copy_group(copy_pass, params_ring, src_id, dst_id, encoder_);
    // Cap each dispatch to <= 16,000,000 bytes (4,000,000 words -> 62,500 <= 65,535 workgroups).
    constexpr uint64_t kMaxChunkBytes = 16000000ull;
    uint64_t copied = 0;
    while (copied < bytes) {
        const uint64_t chunk = std::min(bytes - copied, kMaxChunkBytes);
        ro_pack::CopyOp op{};
        op.src_buffer_id = src_id;
        op.src_byte_offset = src_offset + copied;
        op.dst_buffer_id = dst_id;
        op.dst_byte_offset = dst_offset + copied;
        op.word_len = static_cast<uint32_t>(chunk / 4u);
        copy_params_.emit(encoder_, [this](uint32_t n) { return allocate_ring(n); }, copy_pass.pipeline,
                          copy_bg, params_ring, op);
        copied += chunk;
    }
    compute_pipeline_bound_ = 0;
    compute_groups_.clear();
    compute_pass_valid_ = false;
    const uint32_t pins[4] = {params_ring, src_id, dst_id, copy_bg};
    note_recorded_resources(std::span<const uint32_t>(pins, 4));
    return true;
}

}  // namespace playgta6::gpu::bridge
