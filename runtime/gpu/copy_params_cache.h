#pragma once

// Ring slots already holding a copy dispatch's params in this recording (#2419).
//
// Every runtime copy dispatch (ro_pack entry copies, dyn-heap arena refreshes, relocation-home
// copies) used to upload its 16-byte CopyPassParams into the root-constant ring with its own
// WriteBuffer, about 11k per present in game. Some repeat the params of an earlier copy in the
// same command list (about 12% in game; most repeats are across lists, which this cannot reuse).
// A repeat binds the earlier slot instead: no WriteBuffer packet.
//
// Same reuse rule as the bridge's root-constant uploads: a slot is only reused while the recording
// stays inside one ring lap. CommandListBridge::allocate_ring clears this cache when the recording
// straddles a wrap, and Reset clears it. Bounded: a direct-mapped table, no allocation.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/ro_pack_bridge.h"

namespace playgta6::gpu {

class CopyParamsCache {
public:
    static constexpr size_t kSlots = 64;

    void clear() noexcept {
        for (Entry& e : entries_) {
            e.valid = false;
        }
    }

    // The ring offset for `params`: a cached slot (`*write` false) or `alloc(16)` (`*write` true).
    template <typename Alloc>
    uint32_t offset_for(const ro_pack::CopyPassParams& params, Alloc&& alloc, bool* write) {
        Entry& e = entries_[slot_of(params)];
        if (e.valid && std::memcmp(&e.params, &params, sizeof(params)) == 0) {
            *write = false;
            ++hits_;
            return e.offset;
        }
        // alloc may clear the cache (a ring wrap); the new slot is stored after it.
        const uint32_t offset = alloc(static_cast<uint32_t>(sizeof(ro_pack::CopyPassParams)));
        e.params = params;
        e.offset = offset;
        e.valid = true;
        *write = true;
        return offset;
    }

    // ro_pack::emit_copy_dispatch, with the params WriteBuffer skipped when a slot already holds them.
    // Returns whether it emitted a compute pipeline / bind group 0 (false for a CopyBuffer packet or
    // an empty op): the caller's tracked compute pass state only changes then.
    template <typename Alloc>
    bool emit(CommandEncoder& encoder, Alloc&& alloc, uint32_t copy_pipeline_id, uint32_t copy_bind_group_id,
              uint32_t params_ring_id, const ro_pack::CopyOp& op) {
        if (op.word_len == 0u || copy_pipeline_id == 0u || copy_bind_group_id == 0u || params_ring_id == 0u) {
            return false;
        }
        if (ro_pack::copy_as_packet(op)) {
            ro_pack::emit_copy_buffer(encoder, op);  // one packet, no params slot
            return false;
        }
        bool write = true;
        const uint32_t offset = offset_for(ro_pack::copy_pass_params(op), alloc, &write);
        ro_pack::emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id, offset, op, write);
        return true;
    }

    // emit() for a run of copies with one pipeline: every params upload first, as full `slot_bytes`
    // ring slots through write_buffer_merging (adjacent slots become one WriteBuffer packet), then one
    // SetComputePipeline and a SetBindGroup2 + DispatchCompute per copy. `bind_group(op)` runs in the
    // second phase (it may encode a CreateBindGroup2) and returns the copy's bind group id.
    // With `ranges` (ro_pack_reuse.h per-copy reuse): the pipeline is set right after the uploads and
    // every copy is a SetBindGroup2 + DispatchCompute of its own, whose stream range (begin, end) is
    // stored per op (empty when the op is not emitted), so a submit can leave out any of them.
    // An op that goes out as a CopyBuffer packet (ro_pack::copy_as_packet) is that one packet: no
    // params upload, no pipeline, and `bind_group` is not called for it.
    // Returns whether the run set the copy pipeline (and so bind group 0): a run of CopyBuffer packets
    // leaves the open compute pass's pipeline and bind groups as they were (the consumer reopens the
    // pass with them), and the caller need not set them again.
    template <typename Alloc, typename BindGroupFor>
    bool emit_batch(CommandEncoder& encoder, Alloc&& alloc, uint32_t copy_pipeline_id, uint32_t params_ring_id,
                    uint32_t slot_bytes, std::span<const ro_pack::CopyOp> ops, BindGroupFor&& bind_group,
                    std::vector<std::pair<size_t, size_t>>* ranges = nullptr) {
        if (ranges != nullptr) {
            ranges->clear();
        }
        if (copy_pipeline_id == 0u || params_ring_id == 0u || ops.empty()) {
            return false;
        }
        offsets_.clear();
        bool any_dispatch = false;
        for (const ro_pack::CopyOp& op : ops) {
            if (op.word_len == 0u || ro_pack::copy_as_packet(op)) {
                offsets_.push_back(0u);
                continue;
            }
            any_dispatch = true;
            bool write = true;
            const ro_pack::CopyPassParams params = ro_pack::copy_pass_params(op);
            const uint32_t offset = offset_for(params, alloc, &write);
            if (write) {
                slot_.assign(std::max<uint32_t>(slot_bytes, sizeof(params)), 0u);
                std::memcpy(slot_.data(), &params, sizeof(params));
                encoder.write_buffer_merging(params_ring_id, offset, slot_.data(), static_cast<uint32_t>(slot_.size()));
            }
            offsets_.push_back(offset);
        }
        bool pipeline_set = false;
        if (ranges != nullptr && any_dispatch) {
            encoder.set_compute_pipeline(copy_pipeline_id);
            pipeline_set = true;
        }
        uint32_t bound_group = 0u, bound_offset = 0u;
        for (size_t i = 0; i < ops.size(); ++i) {
            const size_t begin = encoder.size();
            if (ranges != nullptr) {
                ranges->emplace_back(begin, begin);
            }
            if (ops[i].word_len == 0u) {
                continue;
            }
            if (ro_pack::copy_as_packet(ops[i])) {
                ro_pack::emit_copy_buffer(encoder, ops[i]);
                if (ranges != nullptr) {
                    ranges->back().second = encoder.size();
                }
                continue;
            }
            const uint32_t group = bind_group(ops[i]);
            if (group == 0u) {
                continue;
            }
            if (ranges != nullptr) {
                bound_group = 0u;  // every copy binds its own group: each range stands alone
                ranges->back().first = encoder.size();
            }
            if (!pipeline_set) {
                encoder.set_compute_pipeline(copy_pipeline_id);
                pipeline_set = true;
            }
            const uint32_t offset = offsets_[i];
            if (group != bound_group || offset != bound_offset) {
                const GpuSetBindGroup2Payload set{0u, group, 1u, 0u};
                encoder.emit_pod_with_tail(GpuOpcode::SetBindGroup2, set, &offset, sizeof(offset));
                bound_group = group;
                bound_offset = offset;
            }
            encoder.dispatch_compute(ro_pack::copy_dispatch_workgroups(ops[i].word_len), 1u, 1u);
            if (ranges != nullptr) {
                ranges->back().second = encoder.size();
            }
        }
        return pipeline_set;
    }

    uint64_t hits() const noexcept { return hits_; }

private:
    struct Entry {
        ro_pack::CopyPassParams params{};
        uint32_t offset = 0;
        bool valid = false;
    };

    static size_t slot_of(const ro_pack::CopyPassParams& p) noexcept {
        uint64_t h = (uint64_t{p.src_word_offset} << 32 | p.dst_word_offset) * 0x9E3779B97F4A7C15ull;
        h ^= (uint64_t{p.word_count} << 32 | p.stride) * 0xC2B2AE3D27D4EB4Full;
        h ^= h >> 29;
        return static_cast<size_t>(h % kSlots);
    }

    std::array<Entry, kSlots> entries_{};
    uint64_t hits_ = 0;
    std::vector<uint32_t> offsets_;  // emit_batch scratch
    std::vector<uint8_t> slot_;
};

}  // namespace playgta6::gpu
