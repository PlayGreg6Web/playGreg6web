// Writable storage views bound through a relocation home (#2419, Wave 3 / R8 #2): the bridge side,
// kept out of state_bridge.cpp. Planning: storage_home_writeback.h, pool/tracker: storage_home_reloc.h.
#include "gpu/state_bridge.h"

#include <algorithm>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/storage_home_writeback.h"

namespace playgta6::gpu::bridge {

namespace {
// Cap each copy dispatch to <= 16,000,000 bytes (4,000,000 words -> 62,500 <= 65,535 workgroups).
constexpr uint64_t kMaxHomeCopyChunkBytes = 16000000ull;

void append_unique(std::vector<storage_home_reloc::HomeEntry>* dst, const storage_home_reloc::HomeEntry& item) {
    auto it = std::find(dst->begin(), dst->end(), item);
    if (it == dst->end()) {
        dst->push_back(item);
    } else if (item.writable) {
        it->writable = true;
    }
}
}  // namespace

bool CommandListBridge::emit_home_copies_list(std::span<const storage_home_reloc::HomeEntry> entries,
                                              bool in,
                                              bool record_writeback) {
    if (entries.empty()) {
        return false;
    }
    const auto& range_of = device_.options().storage_home_range;
    auto& pool = device_.storage_home_reloc();
    if (!range_of && pool.live_count() == 0u) {
        return false;
    }
    StateBridgeDevice::RoPackCopyPipeline copy_pass{};
    uint32_t params_ring = 0;
    ro_pack_pin_scratch_.clear();
    for (const storage_home_reloc::HomeEntry& w : entries) {
        home_writeback::Range r;
        r.home_id = w.id;
        r.home_offset = w.offset;
        bool resolved = false;
        if (pool.lookup_home(w.id, w.offset, &r.real_id, &r.real_offset, &r.size)) {
            if (r.real_id != 0u && !device_.retired(r.real_id)) {
                const uint64_t alloc = device_.buffer_allocated_size(r.real_id);
                if (alloc == 0ull || r.real_offset < alloc) {
                    if (alloc != 0ull) {
                        r.size = std::min(r.size, alloc - r.real_offset);
                    }
                    resolved = true;
                }
            }
        } else if (range_of) {
            uint64_t va = 0;
            d3d::GpuVaResolution res{};
            if (range_of(w.id, w.offset, &va, &r.size) && device_.resolve_gpu_va(va, &res) &&
                res.resource_id != 0 && res.offset < res.resource_size && !device_.retired(res.resource_id)) {
                r.real_id = res.resource_id;
                r.real_offset = res.offset;
                r.size = std::min(r.size, res.resource_size - res.offset);
                resolved = true;
            }
        }
        home_writeback::Copy c;
        if (!resolved || home_writeback::plan(r, w.offset, w.bytes, &c) != home_writeback::Outcome::Copied) {
            stats_.home_writeback_skipped += record_writeback ? 1u : 0u;
            continue;
        }
        if (copy_pass.pipeline == 0) {
            copy_pass = device_.ro_pack_copy_pipeline(encoder_);
            params_ring = device_.ensure_root_constant_ring(encoder_);
            ro_pack_pin_scratch_.push_back(params_ring);
        }
        const uint32_t src_id = in ? c.real_id : c.home_id;
        const uint32_t dst_id = in ? c.home_id : c.real_id;
        const uint64_t src_base = in ? c.real_offset : c.home_offset;
        const uint64_t dst_base = in ? c.home_offset : c.real_offset;
        const uint32_t copy_bg = device_.ro_pack_copy_group(copy_pass, params_ring, src_id, dst_id, encoder_);
        uint64_t copied = 0;
        while (copied < c.bytes) {
            const uint64_t chunk = std::min(c.bytes - copied, kMaxHomeCopyChunkBytes);
            ro_pack::CopyOp op{};
            op.src_buffer_id = src_id;
            op.src_byte_offset = src_base + copied;
            op.dst_buffer_id = dst_id;
            op.dst_byte_offset = dst_base + copied;
            op.word_len = static_cast<uint32_t>(chunk / 4u);
            copy_params_.emit(encoder_, [this](uint32_t bytes) { return allocate_ring(bytes); }, copy_pass.pipeline,
                              copy_bg, params_ring, op);
            copied += chunk;
        }
        ro_pack_pin_scratch_.push_back(c.home_id);
        ro_pack_pin_scratch_.push_back(c.real_id);
        ro_pack_pin_scratch_.push_back(copy_bg);
        if (record_writeback) {
            ++stats_.home_writebacks;
            stats_.home_writeback_bytes += c.bytes;
        }
    }
    if (ro_pack_pin_scratch_.empty()) {
        return false;
    }
    note_recorded_resources(ro_pack_pin_scratch_);
    return true;
}

bool CommandListBridge::emit_home_copies(bool in) {
    const auto& range_of = device_.options().storage_home_range;
    if (!range_of && device_.storage_home_reloc().live_count() == 0u) {
        return false;
    }
    std::vector<storage_home_reloc::HomeEntry> writes;
    std::vector<storage_home_reloc::HomeEntry> reads;
    for (const BoundGroup& b : compute_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.home_writes) {
            append_unique(&writes, {w.id, w.offset, w.bytes});
        }
        if (in) {
            for (const BoundGroup::WrittenBuffer& r : b.home_reads) {
                const storage_home_reloc::HomeEntry entry{r.id, r.offset, r.bytes};
                if (std::find(writes.begin(), writes.end(), entry) == writes.end()) {
                    append_unique(&reads, entry);
                }
            }
        }
    }
    bool emitted = false;
    if (!writes.empty()) {
        emitted = emit_home_copies_list(writes, in, !in) || emitted;
    }
    if (in && !reads.empty()) {
        emitted = emit_home_copies_list(reads, true, false) || emitted;
    }
    return emitted;
}

bool CommandListBridge::collect_graphics_homes_needing_in(std::vector<storage_home_reloc::HomeEntry>* out_in) {
    out_in->clear();
    const auto& range_of = device_.options().storage_home_range;
    if (!range_of && device_.storage_home_reloc().live_count() == 0u) {
        return false;
    }
    bool need_in = false;
    for (const BoundGroup& b : render_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.home_writes) {
            const storage_home_reloc::HomeEntry entry{w.id, w.offset, w.bytes, true};
            append_unique(out_in, entry);
            if (!pass_home_tracker_.is_copied_in(entry)) {
                need_in = true;
            } else {
                // Already copied in earlier in this render pass (e.g. as read-only): ensure write-out.
                pass_home_tracker_.note_write(entry);
            }
        }
        for (const BoundGroup::WrittenBuffer& r : b.home_reads) {
            const storage_home_reloc::HomeEntry entry{r.id, r.offset, r.bytes, false};
            append_unique(out_in, entry);
            if (!pass_home_tracker_.is_copied_in(entry)) {
                need_in = true;
            }
        }
    }
    return need_in;
}

void CommandListBridge::flush_pass_home_writebacks() {
    if (pass_home_tracker_.has_writes()) {
        const bool emitted = emit_home_copies_list(pass_home_tracker_.writes(), /*in=*/false, /*record_writeback=*/true);
        pass_home_tracker_.clear();
        if (emitted) {
            compute_pipeline_bound_ = 0;
            compute_groups_.clear();
            compute_pass_valid_ = false;
        }
    } else {
        pass_home_tracker_.clear();
    }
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
    dispatch_clamp_batch_.close();
    tracker_.flush_pending_clears();
    tracker_.end_render_pass();
    drain_events();

    const StateBridgeDevice::RoPackCopyPipeline copy_pass = device_.ro_pack_copy_pipeline(encoder_);
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t copy_bg = device_.ro_pack_copy_group(copy_pass, params_ring, src_id, dst_id, encoder_);
    uint64_t copied = 0;
    while (copied < bytes) {
        const uint64_t chunk = std::min(bytes - copied, kMaxHomeCopyChunkBytes);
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
