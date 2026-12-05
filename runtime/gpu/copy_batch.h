#pragma once

// Batched runtime copy dispatches (#2419).
//
// The runtime's own buffer copies (ro_pack header and entry copies, st_spill headers, dyn-heap arena
// refreshes, storage-home copy-in / copy-out) all run through the ro_pack copy pipeline. Emitted one
// at a time, each copy is WriteBuffer(params) + SetComputePipeline + SetBindGroup2 + DispatchCompute,
// and its WriteBuffer splits the worker's compute run. A call site now queues its copies with add()
// and emits them with one flush() before anything else reaches the encoder:
//   - one WriteBuffer for the params of every copy in the flush (one 256-byte ring slot per run),
//   - one SetComputePipeline,
//   - per run: SetBindGroup2 (the run's slot as dynamic offset) + DispatchCompute(x, entries, 1).
// A run is a sequence of adjacent copies with the same bind group (same source and destination
// buffers), at most kRunEntries long. The copy shader reads entry `workgroup_id.y` of its slot, so
// one dispatch copies the whole run. Copies of one run execute concurrently, so a copy joins a run
// only when its destination range is disjoint from every destination range already in the run (and
// the source and destination buffers differ), and only while the run's grid (its largest copy's
// workgroups times its entries) stays within twice the workgroups the copies would use alone (one
// 4 MiB copy next to small ones would otherwise idle-launch its grid per entry); otherwise it starts
// a new run, whose dispatch is a
// separate usage scope that sees the earlier writes. Runs keep their order, and a flush keeps the
// order of the copies relative to the commands around it, so results equal the unbatched copies.
//
// A flush of a single copy keeps the params slot reuse of CopyParamsCache. Bounded: fixed arrays, no
// allocation.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>

#include "gpu/cmd_encoder.h"
#include "gpu/copy_params_cache.h"
#include "gpu/ro_pack_bridge.h"

namespace playgta6::gpu {

namespace copy_batch {

// Where a copy comes from (the breakdown in the `[copy_batch]` line).
enum class Kind : uint8_t { RoPackHeader, RoPackEntry, StSpillHeader, DynHeap, HomeIn, HomeOut, Count };
inline constexpr size_t kKinds = static_cast<size_t>(Kind::Count);
const char* kind_name(Kind kind) noexcept;

inline constexpr uint32_t kRunEntries = 16;        // CopyPassParams per 256-byte ring slot
inline constexpr uint32_t kSlotBytes = 256;        // the copy shader's params binding
inline constexpr uint32_t kMaxPending = 64;        // copies queued before add() flushes itself
inline constexpr uint32_t kMaxSlotsPerWrite = 32;  // 8 KiB params per WriteBuffer

// Process-wide counters (relaxed atomics, added once per flush).
struct Totals {
    std::array<uint64_t, kKinds> copies{};
    std::array<uint64_t, kKinds> bytes{};
    uint64_t flushes = 0;
    uint64_t flushes_by_size[4] = {};  // 1, 2-3, 4-7, 8+ copies
    uint64_t dispatches = 0;           // copy dispatches emitted
    uint64_t merged = 0;               // copies folded into an earlier copy's dispatch
    uint64_t overlap_splits = 0;       // same buffers, overlapping destination: new run
    uint64_t size_splits = 0;          // same buffers, sizes too uneven to share a grid: new run
    uint64_t params_writes = 0;
    uint64_t params_reused = 0;        // single-copy flushes whose params a ring slot already held
    uint64_t mixed_kind_flushes = 0;   // flushes holding copies of more than one kind
};
Totals totals() noexcept;
void reset_totals_for_test() noexcept;

// Per-window `[copy_batch]` line (per present averages); empty on the first call.
class WindowReporter {
public:
    std::string report(uint64_t presents, const Totals& t);

private:
    bool armed_ = false;
    uint64_t prev_presents_ = 0;
    Totals prev_{};
};

}  // namespace copy_batch

class CopyBatch {
public:
    using Kind = copy_batch::Kind;

    // Forgets reusable params slots (ring wrap inside the recording, Reset). Pending copies stay.
    void on_ring_reuse() noexcept { params_.clear(); }

    // Drops pending copies and slots (Reset).
    void clear() noexcept {
        count_ = 0;
        params_.clear();
    }

    bool empty() const noexcept { return count_ == 0; }
    uint32_t pending() const noexcept { return count_; }

    // Queues `op` (bound through `bind_group`). The batch flushes itself first when full.
    template <typename Alloc>
    void add(CommandEncoder& encoder, Alloc&& alloc, uint32_t pipeline, uint32_t params_ring, uint32_t bind_group,
             Kind kind, const ro_pack::CopyOp& op) {
        if (op.word_len == 0u || pipeline == 0u || bind_group == 0u || params_ring == 0u) {
            return;
        }
        if (count_ != 0 && (pipeline != pipeline_ || params_ring != params_ring_)) {
            flush(encoder, alloc);
        }
        if (count_ == copy_batch::kMaxPending) {
            flush(encoder, alloc);
        }
        pipeline_ = pipeline;
        params_ring_ = params_ring;
        pending_[count_++] = Pending{op, bind_group, kind};
    }

    // Emits every queued copy (see the header comment). The caller rebinds its own pipeline after.
    template <typename Alloc>
    void flush(CommandEncoder& encoder, Alloc&& alloc) {
        if (count_ == 0) {
            return;
        }
        Flush f = plan();
        if (count_ == 1) {
            bool write = true;
            const ro_pack::CopyOp& op = pending_[0].op;
            const uint32_t offset = params_.offset_for(ro_pack::copy_pass_params(op), alloc, &write);
            ro_pack::emit_copy_dispatch(encoder, pipeline_, pending_[0].bind_group, params_ring_, offset, op, write);
            f.params_writes = write ? 1u : 0u;
            f.params_reused = write ? 0u : 1u;
        } else {
            // Every params write first (as the unbatched copies did), then the pipeline and the runs.
            std::array<uint32_t, copy_batch::kMaxPending / copy_batch::kMaxSlotsPerWrite + 1> bases{};
            uint32_t chunk = 0;
            for (uint32_t first = 0; first < run_count_; first += copy_batch::kMaxSlotsPerWrite, ++chunk) {
                const uint32_t slots = std::min(run_count_ - first, copy_batch::kMaxSlotsPerWrite);
                bases[chunk] = alloc(slots * copy_batch::kSlotBytes);
                const uint32_t bytes = write_params(first, slots);
                encoder.write_buffer(params_ring_, bases[chunk], staging_.data(), bytes);
                ++f.params_writes;
            }
            encoder.set_compute_pipeline(pipeline_);
            for (uint32_t r = 0; r < run_count_; ++r) {
                const Run& run = runs_[r];
                const uint32_t offset = bases[r / copy_batch::kMaxSlotsPerWrite] +
                                        (r % copy_batch::kMaxSlotsPerWrite) * copy_batch::kSlotBytes;
                const GpuSetBindGroup2Payload set{0u, run.bind_group, 1u, 0u};
                encoder.emit_pod_with_tail(GpuOpcode::SetBindGroup2, set, &offset, sizeof(offset));
                encoder.dispatch_compute(run.groups, run.entries, 1u);
            }
        }
        record(f);
        count_ = 0;
    }

private:
    struct Pending {
        ro_pack::CopyOp op{};
        uint32_t bind_group = 0;
        Kind kind = Kind::RoPackEntry;
    };
    struct Run {
        uint32_t first = 0;    // index into pending_
        uint32_t entries = 0;
        uint32_t groups = 0;   // max copy_dispatch_workgroups over the run
        uint64_t sum_groups = 0;  // the workgroups of the run's copies dispatched alone
        uint32_t bind_group = 0;
    };
    struct Flush {
        uint32_t merged = 0;
        uint32_t overlap_splits = 0;
        uint32_t size_splits = 0;
        uint32_t params_writes = 0;
        uint32_t params_reused = 0;
    };

    Flush plan() noexcept;                                 // fills runs_ from pending_
    uint32_t write_params(uint32_t first_run, uint32_t slots) noexcept;  // fills staging_, returns bytes
    void record(const Flush& f) const noexcept;

    std::array<Pending, copy_batch::kMaxPending> pending_{};
    std::array<Run, copy_batch::kMaxPending> runs_{};
    std::array<uint8_t, copy_batch::kMaxSlotsPerWrite * copy_batch::kSlotBytes> staging_{};
    uint32_t count_ = 0;
    uint32_t run_count_ = 0;
    uint32_t pipeline_ = 0;
    uint32_t params_ring_ = 0;
    CopyParamsCache params_;
};

}  // namespace playgta6::gpu
