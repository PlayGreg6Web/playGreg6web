// Writable storage views bound through a relocation home (#2419, Wave 3 / R8 #2): the bridge side,
// kept out of state_bridge.cpp. Planning: storage_home_writeback.h, pool/tracker: storage_home_reloc.h.
#include "gpu/state_bridge.h"

#include <algorithm>
#include <array>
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

// Stack-backed list of HomeEntry values for emit_home_copies() (Wave 6A / R20, #2419):
// zero heap allocations for <= 32 unique homes in a dispatch; spills to vector only on overflow.
struct InlineHomeList {
    static constexpr size_t kInlineCap = 32u;
    std::array<storage_home_reloc::HomeEntry, kInlineCap> stack{};
    size_t count = 0u;
    std::vector<storage_home_reloc::HomeEntry> overflow;

    bool empty() const noexcept { return count == 0u; }

    bool contains(const storage_home_reloc::HomeEntry& item) const noexcept {
        if (overflow.empty()) {
            for (size_t i = 0; i < count; ++i) {
                if (stack[i] == item) {
                    return true;
                }
            }
            return false;
        }
        return std::find(overflow.begin(), overflow.end(), item) != overflow.end();
    }

    void append_unique(const storage_home_reloc::HomeEntry& item) {
        if (overflow.empty()) {
            for (size_t i = 0; i < count; ++i) {
                if (stack[i] == item) {
                    if (item.writable) {
                        stack[i].writable = true;
                    }
                    return;
                }
            }
            if (count < kInlineCap) {
                stack[count++] = item;
                return;
            }
            overflow.reserve(kInlineCap * 2u);
            overflow.assign(stack.begin(), stack.end());
        } else {
            auto it = std::find(overflow.begin(), overflow.end(), item);
            if (it != overflow.end()) {
                if (item.writable) {
                    it->writable = true;
                }
                return;
            }
        }
        overflow.push_back(item);
        count = overflow.size();
    }

    std::span<const storage_home_reloc::HomeEntry> span() const noexcept {
        return overflow.empty()
                   ? std::span<const storage_home_reloc::HomeEntry>(stack.data(), count)
                   : std::span<const storage_home_reloc::HomeEntry>(overflow.data(), overflow.size());
    }
};

uint64_t combined_home_epoch(StateBridgeDevice& device) {
    const auto& reloc_epoch = device.options().relocation_epoch;
    return (reloc_epoch ? reloc_epoch() : 0ull) ^
           (device.storage_home_reloc().epoch() * 0x9e3779b97f4a7c15ull);
}

bool resolve_home_copy(StateBridgeDevice& device,
                       const storage_home_reloc::HomeEntry& w,
                       home_writeback::Copy* out_copy) {
    const auto& range_of = device.options().storage_home_range;
    auto& pool = device.storage_home_reloc();
    home_writeback::Range r;
    r.home_id = w.id;
    r.home_offset = w.offset;
    bool resolved = false;
    if (pool.lookup_home(w.id, w.offset, &r.real_id, &r.real_offset, &r.size)) {
        if (r.real_id != 0u && !device.retired(r.real_id)) {
            const uint64_t alloc = device.buffer_allocated_size(r.real_id);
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
        if (range_of(w.id, w.offset, &va, &r.size) && device.resolve_gpu_va(va, &res) &&
            res.resource_id != 0 && res.offset < res.resource_size && !device.retired(res.resource_id)) {
            r.real_id = res.resource_id;
            r.real_offset = res.offset;
            r.size = std::min(r.size, res.resource_size - res.offset);
            resolved = true;
        }
    }
    return resolved && home_writeback::plan(r, w.offset, w.bytes, out_copy) == home_writeback::Outcome::Copied;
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
    auto& freshness = pass_home_tracker_.freshness();
    freshness.sync_epoch(combined_home_epoch(device_));

    StateBridgeDevice::RoPackCopyPipeline copy_pass{};
    uint32_t params_ring = 0;
    bool any_copy_dispatched = false;
    ro_pack_pin_scratch_.clear();
    for (const storage_home_reloc::HomeEntry& w : entries) {
        home_writeback::Copy c{};
        if (!resolve_home_copy(device_, w, &c)) {
            stats_.home_writeback_skipped += record_writeback ? 1u : 0u;
            continue;
        }
        if (in && !w.writable &&
            freshness.is_fresh(c.home_id, c.home_offset, c.real_id, c.real_offset, c.bytes)) {
            freshness.note_fresh_skip_in();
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
            any_copy_dispatched |= copy_params_.emit(
                encoder_, [this](uint32_t bytes) { return allocate_ring(bytes); }, copy_pass.pipeline, copy_bg,
                params_ring, op);
            copied += chunk;
        }
        ro_pack_pin_scratch_.push_back(c.home_id);
        ro_pack_pin_scratch_.push_back(c.real_id);
        ro_pack_pin_scratch_.push_back(copy_bg);
        if (in) {
            freshness.note_copy_in();
            if (!w.writable) {
                freshness.mark_fresh(c.home_id, c.home_offset, c.real_id, c.real_offset, c.bytes);
            } else {
                // Upcoming stage will mutate the home; it becomes fresh again only on copy-out.
                freshness.invalidate_home(c.home_id);
            }
        } else {
            freshness.note_copy_out();
            freshness.invalidate_real_except(c.real_id, c.home_id, c.home_offset, c.real_offset, c.bytes);
            freshness.mark_fresh(c.home_id, c.home_offset, c.real_id, c.real_offset, c.bytes);
            device_.note_dyn_heap_gpu_write(c.real_id);
        }
        if (record_writeback) {
            ++stats_.home_writebacks;
            stats_.home_writeback_bytes += c.bytes;
        }
    }
    if (!ro_pack_pin_scratch_.empty()) {
        note_recorded_resources(ro_pack_pin_scratch_);
    }
    return any_copy_dispatched;
}

bool CommandListBridge::emit_home_copies(bool in) {
    const auto& range_of = device_.options().storage_home_range;
    if (!range_of && device_.storage_home_reloc().live_count() == 0u) {
        return false;
    }
    bool any_homes = false;
    for (const BoundGroup& b : compute_groups_) {
        if (!b.home_writes.empty() || (in && !b.home_reads.empty())) {
            any_homes = true;
            break;
        }
    }
    if (!in) {
        auto& freshness = pass_home_tracker_.freshness();
        if (!freshness.empty()) {
            if (compute_pso_ == nullptr || compute_pso_->layout_ == nullptr || compute_pso_->layout_->dyn_heap) {
                freshness.invalidate_all();
            } else {
                for (const BoundGroup& b : compute_groups_) {
                    if (b.writable_storage.overflow) {
                        freshness.invalidate_all();
                        break;
                    }
                    for (uint8_t i = 0; i < b.writable_storage.count; ++i) {
                        const uint32_t written_id = b.writable_storage.ids[i];
                        freshness.invalidate_real(written_id);
                        freshness.invalidate_home(written_id);
                    }
                }
            }
        }
    }
    if (!any_homes) {
        return false;
    }
    InlineHomeList writes;
    InlineHomeList reads;
    for (const BoundGroup& b : compute_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.home_writes) {
            writes.append_unique({w.id, w.offset, w.bytes, true});
        }
        if (in) {
            for (const BoundGroup::WrittenBuffer& r : b.home_reads) {
                const storage_home_reloc::HomeEntry entry{r.id, r.offset, r.bytes, false};
                if (!writes.contains(entry)) {
                    reads.append_unique(entry);
                }
            }
        }
    }
    bool emitted = false;
    if (!writes.empty()) {
        emitted = emit_home_copies_list(writes.span(), in, !in) || emitted;
    }
    if (in && !reads.empty()) {
        emitted = emit_home_copies_list(reads.span(), true, false) || emitted;
    }
    return emitted;
}

bool CommandListBridge::collect_graphics_homes_needing_in(std::vector<storage_home_reloc::HomeEntry>* out_in) {
    out_in->clear();
    const auto& range_of = device_.options().storage_home_range;
    if (!range_of && device_.storage_home_reloc().live_count() == 0u) {
        return false;
    }
    auto& freshness = pass_home_tracker_.freshness();
    freshness.sync_epoch(combined_home_epoch(device_));

    bool need_in = false;
    for (const BoundGroup& b : render_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.home_writes) {
            const storage_home_reloc::HomeEntry entry{w.id, w.offset, w.bytes, true};
            append_unique(out_in, entry);
            if (!pass_home_tracker_.is_copied_in(entry)) {
                need_in = true;
            } else {
                // Already copied in earlier in this render pass (e.g. as read-only): ensure write-out,
                // and invalidate freshness because this draw will mutate the home.
                pass_home_tracker_.note_write(entry);
                freshness.invalidate_home(entry.id);
            }
        }
        for (const BoundGroup::WrittenBuffer& r : b.home_reads) {
            const storage_home_reloc::HomeEntry entry{r.id, r.offset, r.bytes, false};
            if (pass_home_tracker_.is_copied_in(entry)) {
                continue;
            }
            if (std::find(out_in->begin(), out_in->end(), entry) != out_in->end()) {
                continue;
            }
            home_writeback::Copy c{};
            if (resolve_home_copy(device_, entry, &c) &&
                freshness.is_fresh(c.home_id, c.home_offset, c.real_id, c.real_offset, c.bytes)) {
                freshness.note_fresh_skip_in();
                pass_home_tracker_.note_copied_in(entry, /*writable=*/false);
                continue;
            }
            out_in->push_back(entry);
            need_in = true;
        }
    }
    return need_in;
}

void CommandListBridge::flush_pass_home_writebacks() {
    if (pass_home_tracker_.has_writes()) {
        const bool emitted = emit_home_copies_list(pass_home_tracker_.writes(), /*in=*/false, /*record_writeback=*/true);
        pass_home_tracker_.clear_pass_only();
        if (emitted) {
            compute_pipeline_bound_ = 0;
            compute_groups_.clear();
            compute_pass_valid_ = false;
        }
    } else {
        pass_home_tracker_.clear_pass_only();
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
    pass_home_tracker_.freshness().invalidate_real(dst_id);
    pass_home_tracker_.freshness().invalidate_home(dst_id);

    const StateBridgeDevice::RoPackCopyPipeline copy_pass = device_.ro_pack_copy_pipeline(encoder_);
    const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
    const uint32_t copy_bg = device_.ro_pack_copy_group(copy_pass, params_ring, src_id, dst_id, encoder_);
    uint64_t copied = 0;
    bool any_copy_dispatched = false;
    while (copied < bytes) {
        const uint64_t chunk = std::min(bytes - copied, kMaxHomeCopyChunkBytes);
        ro_pack::CopyOp op{};
        op.src_buffer_id = src_id;
        op.src_byte_offset = src_offset + copied;
        op.dst_buffer_id = dst_id;
        op.dst_byte_offset = dst_offset + copied;
        op.word_len = static_cast<uint32_t>(chunk / 4u);
        any_copy_dispatched |= copy_params_.emit(
            encoder_, [this](uint32_t n) { return allocate_ring(n); }, copy_pass.pipeline, copy_bg, params_ring, op);
        copied += chunk;
    }
    // Copies emitted as CopyBuffer packets leave an open compute pass's pipeline and bind groups
    // intact (the consumer ends the pass around CopyBuffer and reopens it with the same bindings).
    // Compute-shader copies inside an open compute pass only clobber the pipeline and group 0.
    if (any_copy_dispatched || !compute_pass_valid_) {
        compute_pipeline_bound_ = 0;
        if (!compute_pass_valid_ || compute_groups_.empty()) {
            compute_groups_.clear();
            compute_pass_valid_ = false;
        } else {
            compute_groups_[0].bind_group_id = 0;
            compute_groups_[0].clear_offsets();
            compute_groups_[0].member = 0;
        }
    }
    const uint32_t pins[4] = {params_ring, src_id, dst_id, copy_bg};
    note_recorded_resources(std::span<const uint32_t>(pins, 4));
    device_.note_dyn_heap_gpu_write(dst_id);
    return true;
}

}  // namespace playgta6::gpu::bridge
