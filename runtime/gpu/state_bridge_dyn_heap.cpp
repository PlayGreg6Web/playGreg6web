// Dynamic descriptor heap view (docs/DYNAMIC_DESCRIPTOR_ABI.md, #2419): the bridge side of a dyn_heap
// dispatch, kept out of state_bridge.cpp. Device state and buffers: dyn_heap_bridge.h.
#include "gpu/state_bridge.h"

#include <functional>

#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::bridge {

dyn_heap::DeviceState& StateBridgeDevice::dyn_heap_state() {
    std::lock_guard lock(objects_mutex_);
    if (dyn_heap_ == nullptr) {
        dyn_heap::DeviceHooks hooks;
        hooks.allocate_id = [this] { return allocate_id(); };
        hooks.emit_device_object = [this](uint32_t id, CommandEncoder& encoder,
                                          const std::function<void(CommandEncoder&)>& emit) {
            emit_device_object(id, encoder, emit);
        };
        hooks.retire = [this](uint32_t id) { retire_dyn_heap_buffer(id); };
        hooks.lookup = [this](uint64_t va, dyn_heap::Resource* out) {
            d3d::GpuVaResolution res{};
            if (!resolve_gpu_va(va, &res) || res.resource_id == 0 || res.offset > va) {
                return false;
            }
            *out = dyn_heap::Resource{res.resource_id, va - res.offset, res.resource_size, 0};
            return true;
        };
        hooks.read_guest = options_.rt_page_reader;
        dyn_heap_ = std::make_unique<dyn_heap::DeviceState>(std::move(hooks));
        dyn_heap_ptr_.store(dyn_heap_.get(), std::memory_order_release);
    }
    return *dyn_heap_;
}

void StateBridgeDevice::retire_dyn_heap_buffer(uint32_t buffer_id) {
    std::vector<uint32_t> stale;
    runtime_group3_cache_.erase_if(
        [buffer_id](const RuntimeGroup3BindGroupKey& k) {
            return k.dyn_meta == buffer_id || k.dyn_arena == buffer_id || k.dyn_arena1 == buffer_id ||
                   k.dyn_arena2 == buffer_id || k.dyn_arena3 == buffer_id;
        },
        &stale);
    // A list recorded before the swap may still bind them: both wait for it to execute.
    for (const uint32_t id : stale) {
        defer_destroy_unrecorded(id);
    }
    defer_destroy_unrecorded(buffer_id);
}

void StateBridgeDevice::note_buffer_upload(uint32_t resource_id, uint64_t offset, const void* data, uint64_t bytes,
                                           CommandEncoder& encoder) {
    if (!dyn_heap::enabled() || resource_id == 0) {
        return;
    }
    dyn_heap::DeviceState* dyn = dyn_heap_ptr_.load(std::memory_order_acquire);
    if (dyn == nullptr) {
        dyn = &dyn_heap_state();  // once: the write log has to start before the first dyn_heap dispatch
    }
    dyn->note_cpu_write(resource_id, offset, data, bytes, encoder);
}

void StateBridgeDevice::note_dyn_heap_gpu_write(uint32_t resource_id) {
    if (!dyn_heap::enabled() || resource_id == 0) {
        return;
    }
    dyn_heap::DeviceState* dyn = dyn_heap_ptr_.load(std::memory_order_acquire);
    if (dyn == nullptr) {
        dyn = &dyn_heap_state();
    }
    dyn->note_gpu_write(resource_id);
}

bool CommandListBridge::prepare_dyn_heap(dyn_heap::Bindings* out) {
    dyn_heap::DeviceState& dyn = device_.dyn_heap_state();
    if (dyn_list_serial_ == 0) {
        dyn_list_serial_ = dyn.next_serial();
    }
    const d3d::DescriptorHeap* heap = root_args_.bound_heap(d3d::DescriptorHeapType::CbvSrvUav);
    *out = dyn.prepare(heap, device_.options().slot_source, dyn_list_serial_, false, encoder_, &dyn_copies_scratch_);
    if (!out->valid()) {
        return false;
    }
    ro_pack_pin_scratch_.clear();
    ro_pack_pin_scratch_.push_back(out->meta);
    ro_pack_pin_scratch_.push_back(out->arena);
    ro_pack_pin_scratch_.push_back(out->ctx);
    ro_pack_pin_scratch_.push_back(out->arena1);
    ro_pack_pin_scratch_.push_back(out->arena2);
    ro_pack_pin_scratch_.push_back(out->arena3);
    if (!dyn_copies_scratch_.empty()) {
        // The sources are buffers this list does not otherwise reference, so the title may release
        // one at any time. Pin them first, then drop the copies whose resource was released before
        // the pin (unregister_resources forgets it in the view first): a released source is then
        // either skipped here or its destroy waits for this list (a copy bind group over a destroyed
        // buffer was an "unknown bind group" on the worker).
        for (const dyn_heap::CopyOp& c : dyn_copies_scratch_) {
            ro_pack_pin_scratch_.push_back(c.resource_id);
        }
        note_recorded_resources(ro_pack_pin_scratch_);
        ro_pack_pin_scratch_.resize(6);
        dyn.confirm_copies(&dyn_copies_scratch_);
    }
    if (!dyn_copies_scratch_.empty()) {
        if (ro_pack::copy_buffer_packet()) {
            // Hardware DMA CopyBuffer packets (opcode 57): one packet per resident resource, no
            // 16 MiB compute-copy chunking, no params-ring pressure, and open compute pass state
            // survives across the copy run (the executor ends/reopens the pass around copies).
            for (const dyn_heap::CopyOp& c : dyn_copies_scratch_) {
                const uint32_t dst_arena = out->arena_id(c.arena_index);
                if (c.bytes == 0u || c.resource_id == dst_arena || dst_arena == 0u) {
                    continue;
                }
                GpuCopyBufferPayload cp{};
                cp.dst_id = dst_arena;
                cp.src_id = c.resource_id;
                cp.dst_offset = c.arena_offset;
                cp.src_offset = c.src_offset;
                cp.size = c.bytes;
                encoder_.emit_packet(kGpuOpcodeCopyBuffer, &cp, sizeof(cp));
                ro_pack_pin_scratch_.push_back(c.resource_id);
            }
        } else {
            // Arena refreshes run as copy dispatches before the stage's (same compute pass: each dispatch
            // is its own usage scope, so the stage sees the copied bytes).
            const StateBridgeDevice::RoPackCopyPipeline copy_pass = device_.ro_pack_copy_pipeline(encoder_);
            const uint32_t params_ring = device_.ensure_root_constant_ring(encoder_);
            ro_pack_pin_scratch_.push_back(params_ring);
            bool copy_dispatched = false;
            constexpr uint64_t kMaxDynCopyChunkBytes = 16000000ull;  // <= 62,500 workgroups (< 65,535 limit)
            for (const dyn_heap::CopyOp& c : dyn_copies_scratch_) {
                const uint32_t dst_arena = out->arena_id(c.arena_index);
                const uint32_t copy_bg = device_.ro_pack_copy_group(copy_pass, params_ring, c.resource_id,
                                                                    dst_arena, encoder_);
                add_recorded_resource(copy_bg);  // at once: another recorder's LRU touch may evict it
                for (uint64_t copied = 0; copied < c.bytes; copied += kMaxDynCopyChunkBytes) {
                    const uint64_t chunk = std::min(c.bytes - copied, kMaxDynCopyChunkBytes);
                    ro_pack::CopyOp op{};
                    op.src_buffer_id = c.resource_id;
                    op.src_byte_offset = c.src_offset + copied;
                    op.dst_buffer_id = dst_arena;
                    op.dst_byte_offset = c.arena_offset + copied;
                    op.word_len = static_cast<uint32_t>(chunk / 4u);
                    copy_dispatched |= copy_params_.emit(
                        encoder_, [this](uint32_t bytes) { return allocate_ring(bytes); }, copy_pass.pipeline, copy_bg,
                        params_ring, op);
                }
                ro_pack_pin_scratch_.push_back(c.resource_id);
                ro_pack_pin_scratch_.push_back(copy_bg);
            }
            // CopyBuffer packets leave an open compute pass's pipeline and groups to the consumer's reopen
            // (see prepare_ro_pack); a copy dispatch replaced them.
            if (copy_dispatched || !compute_pass_valid_) {
                compute_pipeline_bound_ = 0;
                compute_groups_.clear();
                compute_pass_valid_ = false;
            }
        }
    }
    note_recorded_resources(ro_pack_pin_scratch_);
    return true;
}

void CommandListBridge::note_dyn_heap_writes() {
    dyn_heap::DeviceState& dyn = device_.dyn_heap_state();
    for (const BoundGroup& b : compute_groups_) {
        for (const BoundGroup::WrittenBuffer& w : b.written_buffers) {
            if (w.bytes != 0u) {
                dyn.note_gpu_write_range(w.id, w.offset, w.bytes);
            } else {
                dyn.note_gpu_write(w.id);
            }
        }
    }
}
}  // namespace playgta6::gpu::bridge
