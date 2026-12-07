// DispatchIndirect clamp batching + recording-time texture sync dedup (Wave 3 / R6 #5, #2419).
//
// 1. DispatchClampBatch (R6 #5a):
//    Consecutive ExecuteIndirect(Dispatch) calls in the same command list without intervening UAV
//    writes to the next call's argument/count buffers can move their clamp pass into patchable
//    slots reserved directly behind the first clamp of the run. All clamps in the batch share the
//    same clamp compute pipeline, so joined slots omit redundant SetComputePipeline packets
//    (108 bytes per slot instead of 120), run in a single compute pass burst before the consumer
//    DispatchIndirects, and leave the consumer compute pipeline + bind groups intact between
//    consecutive DispatchIndirects. Any intervening UAV write to the target arg/count buffer,
//    ResourceBarrier, DispatchCompute, CopyBuffer, ClearBuffer, render pass, ring wrap, or unknown
//    opcode closes/rejects batching to preserve 100% identical GPU-ordered semantics.
//
// 2. RecordingTextureSyncDedup (R6 #5d):
//    Zero-alloc fixed-capacity generation-stamped open-addressed dedup cache keyed by
//    (texture_id, generation) that avoids redundant sync_texture_memory calls across consecutive
//    draws/dispatches in the same command list recording (or within a single execute refresh).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/storage_home_reloc.h"

namespace playgta6::gpu::bridge {

// Clamps per DispatchIndirect batch run (1 inline clamp + 7 patchable same-pipeline slots).
inline constexpr uint32_t kDispatchClampBatchSize = 8u;
// Encoded size of one joined same-pipeline clamp slot (WriteBuffer 56B + SetBindGroup2 32B + DispatchCompute 20B).
inline constexpr uint32_t kDispatchClampSlotBytes = 108u;

static_assert(sizeof(GpuPacketHeader) + sizeof(GpuWriteBufferPayload) + 32u +
                  sizeof(GpuPacketHeader) + sizeof(GpuSetBindGroup2Payload) + 8u +
                  sizeof(GpuPacketHeader) + sizeof(GpuDispatchComputePayload) ==
              kDispatchClampSlotBytes,
              "kDispatchClampSlotBytes must match WriteBuffer(32B) + SetBindGroup2(2 offsets) + DispatchCompute");

struct DispatchClampBatchStats {
    uint64_t runs_opened = 0;
    uint64_t slots_joined = 0;
    uint64_t pipelines_elided = 0;
    uint64_t rejected_written = 0;
    uint64_t rejected_full = 0;
    uint64_t rejected_pipeline = 0;
    uint64_t closed_window_wrap = 0;
    uint64_t closed_barrier = 0;
    uint64_t closed_uav_unknown = 0;
    uint64_t closed_table_overflow = 0;
    uint64_t dispatches_scanned = 0;
};

// Encodes one joined DispatchIndirect clamp slot without a redundant SetComputePipeline packet
// (the run's first inline clamp already bound `pipeline` in the same compute pass).
// When `emit_params_write` is false (dedup hit on an earlier WriteBuffer in the same ring lap),
// emits a Nop of identical encoded size so the reserved kDispatchClampSlotBytes stays exact.
inline void encode_dispatch_clamp_slot(CommandEncoder& enc,
                                       uint32_t params_ring,
                                       uint32_t params_offset,
                                       const uint32_t (&params)[8],
                                       uint32_t group,
                                       uint32_t window,
                                       uint32_t count,
                                       bool emit_params_write = true) {
    if (emit_params_write) {
        enc.write_buffer(params_ring, params_offset, params, sizeof(params));
    } else {
        constexpr uint32_t kWritePacketBytes =
            static_cast<uint32_t>(sizeof(GpuPacketHeader) + sizeof(GpuWriteBufferPayload) + sizeof(params));
        enc.nop_padded(kWritePacketBytes - static_cast<uint32_t>(sizeof(GpuPacketHeader)));
    }
    const GpuSetBindGroup2Payload set{0u, group, 2u, 0u};
    const uint32_t offsets[2] = {params_offset, window};
    enc.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set), offsets, sizeof(offsets));
    enc.dispatch_compute((count + 63u) / 64u, 1u, 1u);
}

class DispatchClampBatch {
public:
    static constexpr size_t kNoSlot = ~size_t{0};
    static constexpr size_t kWrittenTableCapacity = 128u;
    static constexpr uint32_t kWrittenMaxEntries = 96u;

    bool open() const noexcept { return open_; }
    uint32_t pipeline_id() const noexcept { return pipeline_id_; }
    uint32_t joined() const noexcept { return used_; }
    uint32_t remaining_slots() const noexcept { return open_ && used_ < max_join_slots_ ? (max_join_slots_ - used_) : 0u; }
    size_t next_slot_offset() const noexcept {
        return (open_ && used_ < max_join_slots_) ? (reserve_ + static_cast<size_t>(used_) * slot_bytes_) : kNoSlot;
    }
    uint32_t written_count() const noexcept { return written_count_; }
    const DispatchClampBatchStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

    void begin(size_t reserve_offset,
               size_t slot_bytes,
               size_t scanned_to,
               uint32_t window,
               uint32_t pipeline_id,
               uint32_t clamp_ring_buffer,
               uint32_t max_join_slots = kDispatchClampBatchSize - 1u) noexcept {
        open_ = true;
        reserve_ = reserve_offset;
        slot_bytes_ = slot_bytes;
        scanned_ = scanned_to;
        used_ = 0u;
        max_join_slots_ = max_join_slots;
        last_window_ = window;
        pipeline_id_ = pipeline_id;
        clamp_ring_buffer_ = clamp_ring_buffer;
        clear_written();
        ++stats_.runs_opened;
    }

    void close() noexcept {
        open_ = false;
        clear_written();
    }

    void note_barrier() noexcept {
        if (open_) {
            ++stats_.closed_barrier;
            close();
        }
    }

    void note_unknown_uav_write() noexcept {
        if (open_) {
            ++stats_.closed_uav_unknown;
            close();
        }
    }

    bool note_buffer_written(uint32_t id) noexcept {
        if (!open_ || id == 0u) {
            return false;
        }
        if (!insert_written(id)) {
            ++stats_.closed_table_overflow;
            close();
            return false;
        }
        return true;
    }

    bool is_written(uint32_t id) const noexcept {
        if (written_count_ == 0u || id == 0u) {
            return false;
        }
        size_t idx = hash_u32(id) & (kWrittenTableCapacity - 1u);
        for (size_t probe = 0; probe < kWrittenTableCapacity; ++probe) {
            if (written_epochs_[idx] != written_epoch_) {
                return false;
            }
            if (written_keys_[idx] == id) {
                return true;
            }
            idx = (idx + 1u) & (kWrittenTableCapacity - 1u);
        }
        return false;
    }

    // Walks packets encoded since `scanned_`. Recognizes plain state/binding packets, WriteBuffer
    // (marks its target buffer written), and consumer DispatchIndirect packets reading from the
    // clamp ring (whose writable UAV buffer IDs are explicitly recorded via note_buffer_written).
    // Any other buffer-mutating or pass-breaking packet closes the batch immediately.
    void scan(const uint8_t* data, size_t size) noexcept {
        if (!open_) {
            return;
        }
        if (data == nullptr || size < scanned_) {
            close();
            return;
        }
        while (open_) {
            const size_t remaining = size - scanned_;
            if (remaining < sizeof(GpuPacketHeader)) {
                break;
            }
            GpuPacketHeader h{};
            std::memcpy(&h, data + scanned_, sizeof(h));
            if (h.payload_bytes > remaining - sizeof(GpuPacketHeader)) {
                break;
            }
            const size_t end = scanned_ + sizeof(h) + static_cast<size_t>(h.payload_bytes);
            note_packet(static_cast<GpuOpcode>(h.opcode), data + scanned_ + sizeof(h), h.payload_bytes);
            scanned_ = end;
        }
    }

    // Decides whether a DispatchIndirect clamp reading `args` / `count` (0 = none), targeting
    // `window`, and using `pipeline_id` may move into the next reserved slot. Call scan() first.
    size_t try_join(uint32_t args, uint32_t count, uint32_t window, uint32_t pipeline_id) noexcept {
        if (!open_) {
            return kNoSlot;
        }
        if (used_ >= max_join_slots_) {
            ++stats_.rejected_full;
            return kNoSlot;
        }
        if (pipeline_id != pipeline_id_) {
            ++stats_.rejected_pipeline;
            return kNoSlot;
        }
        if (window <= last_window_) {
            ++stats_.closed_window_wrap;
            close();
            return kNoSlot;
        }
        if (is_written(args) || (count != 0u && is_written(count))) {
            ++stats_.rejected_written;
            return kNoSlot;
        }
        last_window_ = window;
        ++stats_.slots_joined;
        ++stats_.pipelines_elided;
        return reserve_ + static_cast<size_t>(used_++) * slot_bytes_;
    }

private:
    static constexpr uint32_t hash_u32(uint32_t x) noexcept {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    void clear_written() noexcept {
        written_count_ = 0u;
        ++written_epoch_;
        if (written_epoch_ == 0u) {
            written_epochs_.fill(0u);
            written_epoch_ = 1u;
        }
    }

    bool insert_written(uint32_t id) noexcept {
        size_t idx = hash_u32(id) & (kWrittenTableCapacity - 1u);
        for (size_t probe = 0; probe < kWrittenTableCapacity; ++probe) {
            if (written_epochs_[idx] != written_epoch_) {
                if (written_count_ >= kWrittenMaxEntries) {
                    return false;
                }
                written_epochs_[idx] = written_epoch_;
                written_keys_[idx] = id;
                ++written_count_;
                return true;
            }
            if (written_keys_[idx] == id) {
                return true;
            }
            idx = (idx + 1u) & (kWrittenTableCapacity - 1u);
        }
        return false;
    }

    void note_packet(GpuOpcode op, const uint8_t* payload, uint32_t bytes) noexcept {
        using O = GpuOpcode;
        switch (op) {
        case O::WriteBuffer:
            if (bytes >= sizeof(uint32_t)) {
                uint32_t id = 0;
                std::memcpy(&id, payload, sizeof(id));
                if (!insert_written(id)) {
                    ++stats_.closed_table_overflow;
                    close();
                }
            } else {
                ++stats_.closed_barrier;
                close();
            }
            return;
        case O::DispatchIndirect:
            if (bytes >= sizeof(GpuIndirectPayload)) {
                GpuIndirectPayload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (clamp_ring_buffer_ != 0u && p.buffer_id == clamp_ring_buffer_) {
                    ++stats_.dispatches_scanned;
                    return;
                }
            }
            ++stats_.closed_barrier;
            close();
            return;
        // Pure state/creation packets that cannot mutate indirect arg/count buffers:
        case O::Nop:
        case O::CreateShaderModule:
        case O::CreateTexture:
        case O::WriteTexture:
        case O::CreateSampler:
        case O::CreateBindGroup:
        case O::SetBindGroup:
        case O::CreateComputePipeline:
        case O::SetComputePipeline:
        case O::CreateBindGroupLayout:
        case O::CreatePipelineLayout:
        case O::CreateRenderPipeline:
        case O::CreateRenderPipeline2:
        case O::CreateComputePipeline2:
        case O::CreateBindGroup2:
        case O::SetBindGroup2:
        case O::CreateSampler2:
        case O::CreateTexture2:
            return;
        // Anything else (DispatchCompute, render pass, draws, CreateBuffer, DestroyResource,
        // Readback*, Present, BeginFrame, unknown extension opcodes) closes the batch.
        default:
            ++stats_.closed_barrier;
            close();
            return;
        }
    }

    bool open_ = false;
    size_t reserve_ = 0;
    size_t slot_bytes_ = 0;
    size_t scanned_ = 0;
    uint32_t used_ = 0;
    uint32_t max_join_slots_ = kDispatchClampBatchSize - 1u;
    uint32_t last_window_ = 0;
    uint32_t pipeline_id_ = 0;
    uint32_t clamp_ring_buffer_ = 0;
    uint32_t written_count_ = 0;
    uint32_t written_epoch_ = 1u;
    std::array<uint32_t, kWrittenTableCapacity> written_keys_{};
    std::array<uint32_t, kWrittenTableCapacity> written_epochs_{};
    DispatchClampBatchStats stats_{};
};

// Zero-alloc fixed-capacity open-addressed dedup cache for recording-time texture syncs (R6 #5d).
// Keys on (tex_id, generation). Clearing is O(1) via generation epoch bump.
class RecordingTextureSyncDedup {
public:
    static constexpr size_t kCapacity = 256u;
    static constexpr uint32_t kMaxLoad = 192u;

    // Returns true if (tex_id, generation) was already synced; otherwise inserts it and returns false.
    bool check_and_mark(uint32_t tex_id, uint64_t generation) noexcept {
        if (tex_id == 0u) {
            return false;
        }
        size_t idx = hash_u32(tex_id) & (kCapacity - 1u);
        for (size_t probe = 0; probe < kCapacity; ++probe) {
            if (slot_epochs_[idx] != epoch_) {
                if (count_ >= kMaxLoad) {
                    clear();
                    idx = hash_u32(tex_id) & (kCapacity - 1u);
                }
                slot_epochs_[idx] = epoch_;
                slot_valid_[idx] = 1u;
                tex_ids_[idx] = tex_id;
                generations_[idx] = generation;
                ++count_;
                ++misses_;
                return false;
            }
            if (tex_ids_[idx] == tex_id) {
                if (slot_valid_[idx] != 0u && generations_[idx] == generation) {
                    ++hits_;
                    return true;
                }
                slot_valid_[idx] = 1u;
                generations_[idx] = generation;
                ++misses_;
                return false;
            }
            idx = (idx + 1u) & (kCapacity - 1u);
        }
        clear();
        return check_and_mark(tex_id, generation);
    }

    // Invalidates a single texture ID (e.g. on WriteTexture) while preserving linear-probe chains.
    void invalidate(uint32_t tex_id) noexcept {
        if (count_ == 0u || tex_id == 0u) {
            return;
        }
        size_t idx = hash_u32(tex_id) & (kCapacity - 1u);
        for (size_t probe = 0; probe < kCapacity; ++probe) {
            if (slot_epochs_[idx] != epoch_) {
                return;
            }
            if (tex_ids_[idx] == tex_id) {
                slot_valid_[idx] = 0u;
                return;
            }
            idx = (idx + 1u) & (kCapacity - 1u);
        }
    }

    void clear() noexcept {
        count_ = 0u;
        ++epoch_;
        if (epoch_ == 0u) {
            slot_epochs_.fill(0u);
            epoch_ = 1u;
        }
    }

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    void reset_stats() noexcept {
        hits_ = 0u;
        misses_ = 0u;
    }

private:
    static constexpr uint32_t hash_u32(uint32_t x) noexcept {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    uint32_t count_ = 0u;
    uint32_t epoch_ = 1u;
    std::array<uint32_t, kCapacity> tex_ids_{};
    std::array<uint64_t, kCapacity> generations_{};
    std::array<uint32_t, kCapacity> slot_epochs_{};
    std::array<uint8_t, kCapacity> slot_valid_{};
    uint64_t hits_ = 0u;
    uint64_t misses_ = 0u;
};

}  // namespace playgta6::gpu::bridge
