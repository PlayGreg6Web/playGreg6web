#pragma once

// GPU -> CPU read-back ordering and non-blocking readback ring (G66, G84).
//
// Copies into CPU-visible memory (readback-heap buffers, texture regions copied into a placed
// footprint), occlusion queries, GPU pass timestamps, and compute readbacks (auto-exposure / GPU
// culling) become ReadbackBuffer / ReadbackTexture packets (playgta6_abi.h). The consumer runs
// them in stream order, writes the bytes into guest memory and then adds 1 to a u32 completion
// counter this gate owns. Fences are signalled on the CPU at submission (CommandQueue::Signal), so
// without a hold the title would see a fence complete before its read-back data arrived.
//
// The gate counts the read-backs it issued and tracks bounded ring metadata per readback kind so
// callers can poll completion non-blockingly (`is_complete`, `try_poll_slot`,
// `drain_completed_slots`) without stalling the main thread. A queue signal issued while some
// readbacks are still outstanding (or while earlier signals are held) is parked with the issue
// count at that moment and released, in order, once the completion counter reaches it. Release
// calls the signal itself (Fence::signal_from_queue), so the fence publish rules
// (DeviceOptions::fence_publish_lag) apply unchanged afterwards: this is an extra hold in front of
// them, not a change to them.
//
// #2419: completions are matched by seq, not by count. The consumer adds 1 to the counter for every
// read-back it finishes, in whatever order they finish (mapAsync resolves out of issue order). A
// consumer that sets DoneBlock::consumer_reports_seq also stores each finished read-back's seq in
// its slot first; the gate then counts read-backs done only up to the first one whose own seq was
// not reported yet. A later read-back finishing first no longer completes (and frees the scratch
// of) an earlier one whose copy is still in flight. Count-only consumers keep the old meaning.
//
// By default a held signal is only ever released by the consumer's completion: nothing is published
// before the bytes landed. `timeout` is a diagnostic: a signal held longer logs a loud warning once and
// is counted (ReadbackTimeouts), but stays held. With set_release_on_timeout a signal held past the
// release timeout is released anyway (#2419: a read-back the browser never answers parked the title's
// render thread forever): the read-backs up to the one it waited for are written off (`abandoned`, a
// seq watermark), so the signals behind them do not each wait the timeout again. Only the release
// decision uses the watermark: ranges stay pending and their scratch alive until the consumer reports
// each seq itself (per seq, #2419), so a late copy never lands in a freed buffer. Builds without a
// consumer construct the gate with hold = false, so they never park.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/compute_readback_dedup.h"
#include "gpu/readback_hold_trace.h"

namespace playgta6::gpu::d3d12_guest {

// Tracks the most recently encoded ReadbackBuffer packet on a CommandList so immediately adjacent
// contiguous buffer readbacks (same source buffer, same done_addr, contiguous src_offset, guest VA,
// and host dst_addr, with no intervening packets encoded) can be coalesced in place by patching the
// prior packet's `size` field without disturbing encoder framing or ro_pack_segments (#2419).
struct ReadbackBufferCoalesceState {
    // Cap coalesced readbacks at the browser staging pool's max pooled buffer (4 MiB) so coalescing
    // stays on the pooled staging path instead of forcing unpooled allocations.
    static constexpr uint64_t kMaxCoalescedBytes = 4ull * 1024ull * 1024ull;

    bool valid = false;
    size_t seq_offset = 0;   // byte offset of GpuReadbackBufferPayload inside CommandEncoder
    size_t encoder_end = 0;  // encoder.size() immediately after that packet
    uint32_t buffer_id = 0;
    uint64_t src_offset = 0;
    uint64_t size = 0;
    uint64_t guest_va = 0;
    uint64_t dst_addr = 0;
    uint64_t done_addr = 0;

    void reset() noexcept { valid = false; }

    void note_emitted(GpuOpcode opcode, size_t payload_offset, size_t enc_end, const void* payload,
                      uint32_t payload_bytes, uint64_t va) noexcept {
        if (opcode != GpuOpcode::ReadbackBuffer || payload == nullptr ||
            payload_bytes != sizeof(GpuReadbackBufferPayload)) {
            valid = false;
            return;
        }
        GpuReadbackBufferPayload p{};
        std::memcpy(&p, payload, sizeof(p));
        valid = true;
        seq_offset = payload_offset;
        encoder_end = enc_end;
        buffer_id = p.buffer_id;
        src_offset = p.src_offset;
        size = p.size;
        guest_va = va;
        dst_addr = p.dst_addr;
        done_addr = p.done_addr;
    }

    bool can_coalesce(size_t cur_encoder_size, size_t last_seq_offset, bool last_retile,
                      const GpuReadbackBufferPayload& next, uint64_t next_va,
                      uint64_t* merged_size_out) const noexcept {
        if (!valid || last_retile || cur_encoder_size != encoder_end || last_seq_offset != seq_offset) {
            return false;
        }
        if (next.buffer_id != buffer_id || next.done_addr != done_addr || next.size == 0) {
            return false;
        }
        constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
        if (next.size > kU64Max - size) {
            return false;
        }
        const uint64_t merged = size + next.size;
        if (merged > kMaxCoalescedBytes ||
            merged > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }
        if (src_offset > kU64Max - size || guest_va > kU64Max - size || dst_addr > kU64Max - size) {
            return false;
        }
        if (next.src_offset != src_offset + size || next_va != guest_va + size ||
            next.dst_addr != dst_addr + size) {
            return false;
        }
        if (merged_size_out != nullptr) {
            *merged_size_out = merged;
        }
        return true;
    }

    template <typename VerifyHostSpan>
    bool try_coalesce(CommandEncoder& encoder, size_t last_seq_offset, bool last_retile, uint64_t& last_bytes,
                      const void* payload, uint32_t payload_bytes, uint64_t next_va,
                      VerifyHostSpan&& verify_host_span) {
        if (payload == nullptr || payload_bytes != sizeof(GpuReadbackBufferPayload)) {
            return false;
        }
        GpuReadbackBufferPayload next{};
        std::memcpy(&next, payload, sizeof(next));
        uint64_t merged = 0;
        if (!can_coalesce(encoder.size(), last_seq_offset, last_retile, next, next_va, &merged)) {
            return false;
        }
        if (verify_host_span(guest_va, static_cast<size_t>(merged)) !=
            reinterpret_cast<void*>(static_cast<uintptr_t>(dst_addr))) {
            return false;
        }
        if (!encoder.patch(seq_offset + offsetof(GpuReadbackBufferPayload, size), &merged, sizeof(merged))) {
            return false;
        }
        last_bytes = merged;
        size = merged;
        return true;
    }
};

// Bounded per-Fence mapping from signaled fence values to blocking readback sequence watermarks
// so CommandQueue::Wait(fence, val) propagates exact cross-queue readback dependencies into the
// waiting queue's last_blocking_readback_seq_ without over-parking unrelated queues (#2419).
class FenceReadbackWatermarks {
public:
    static constexpr size_t kCapacity = 64;

    uint64_t max_seq() const noexcept { return max_seq_.load(std::memory_order_acquire); }

    // Caller holds Fence::mutex_.
    void note_locked(uint64_t fence_value, uint64_t readback_seq) noexcept {
        if (readback_seq == 0) {
            return;
        }
        if (count_ > 0) {
            const size_t prev_idx = (write_idx_ + kCapacity - 1u) % kCapacity;
            if (entries_[prev_idx].fence_value == fence_value) {
                if (readback_seq > entries_[prev_idx].readback_seq) {
                    entries_[prev_idx].readback_seq = readback_seq;
                    if (readback_seq > max_seq_.load(std::memory_order_relaxed)) {
                        max_seq_.store(readback_seq, std::memory_order_release);
                    }
                }
                return;
            }
        }
        if (count_ == kCapacity) {
            const uint64_t evicted = entries_[write_idx_].readback_seq;
            if (evicted > evicted_max_seq_) {
                evicted_max_seq_ = evicted;
            }
        } else {
            ++count_;
        }
        entries_[write_idx_] = Entry{fence_value, readback_seq};
        write_idx_ = (write_idx_ + 1u) % kCapacity;
        if (readback_seq > max_seq_.load(std::memory_order_relaxed)) {
            max_seq_.store(readback_seq, std::memory_order_release);
        }
    }

    // Caller holds Fence::mutex_. Returns the max readback seq associated with any signaled fence
    // value <= `fence_value` (preserving the max evicted watermark on ring overflow).
    uint64_t seq_for_locked(uint64_t fence_value) const noexcept {
        uint64_t best = evicted_max_seq_;
        for (size_t i = 0; i < count_; ++i) {
            if (entries_[i].fence_value <= fence_value && entries_[i].readback_seq > best) {
                best = entries_[i].readback_seq;
            }
        }
        return best;
    }

private:
    struct Entry {
        uint64_t fence_value = 0;
        uint64_t readback_seq = 0;
    };
    std::array<Entry, kCapacity> entries_{};
    size_t count_ = 0;
    size_t write_idx_ = 0;
    uint64_t evicted_max_seq_ = 0;
    std::atomic<uint64_t> max_seq_{0};
};

// ReadbackKind is defined in gpu/readback_hold_trace.h.

// Snapshot of a single readback ring slot returned by non-blocking query / drain helpers.
struct ReadbackSlot {
    uint64_t seq = 0;           // 1-based monotonic 64-bit sequence number
    uint64_t guest_va = 0;      // guest virtual address written by consumer
    uint64_t bytes = 0;         // byte count written by consumer (0 allowed)
    ReadbackKind kind = ReadbackKind::Buffer;
    uint32_t tag = 0;           // caller-defined tag (e.g. query index, pass id, dispatch id)
    uint32_t ring_index = 0;    // seq % ring_capacity
    bool completed = false;
};

class ReadbackGate {
public:
    static constexpr size_t kDefaultRingCapacity = 256;
    static constexpr size_t kMinRingCapacity = 16;
    static constexpr size_t kMaxRingCapacity = 16384;
    static constexpr size_t kKindCount = static_cast<size_t>(ReadbackKind::Count);
    // Default bounded memory limits so stalled/lost consumers cannot grow pending queues without bound.
    static constexpr uint64_t kDefaultMaxPendingBytes = 64ull * 1024ull * 1024ull;
    static constexpr size_t kDefaultMaxParkedSignals = 1024;
    static constexpr size_t kMinMaxPendingRanges = 256;
    // Default idle timeout after which an empty ReadbackGate poller thread retires cleanly (#2419, #663).
    static constexpr std::chrono::milliseconds kDefaultPollerIdleRetireTimeout{1000};
    // #2419: per-seq completion slots after the counter at done_address() (see DoneBlock).
    static constexpr uint32_t kDoneSeqMagic = 0x51534252u;  // 'RBSQ'
    static constexpr uint32_t kDoneSeqSlots = 4096;         // power of two

    // The block at done_address(), shared with the consumer (offsets are ABI: 0, 4, 8, 12, 16).
    // The consumer finishing read-back `seq` (data written, or never to be written) stores 1 in
    // consumer_reports_seq, then (uint32_t)seq in slots[seq % slot_count], then adds 1 to count.
    struct DoneBlock {
        std::atomic<uint32_t> count{0};
        uint32_t magic = kDoneSeqMagic;
        uint32_t slot_count = kDoneSeqSlots;
        std::atomic<uint32_t> consumer_reports_seq{0};
        std::array<std::atomic<uint32_t>, kDoneSeqSlots> slots{};
    };

    struct Stats {
        uint64_t issued = 0;
        uint64_t bytes = 0;
        uint64_t completed = 0;       // monotonic 64-bit counter value seen (completions the consumer reported)
        uint64_t timeouts = 0;        // held signals that passed the diagnostic timeout
        uint64_t signals_held = 0;    // queue signals parked behind a read-back
        uint64_t signals_pending = 0; // parked now
        bool holding = false;         // signals are held (enabled and not given up)
        // Non-blocking readback ring telemetry (G84).
        uint64_t pending = 0;              // in-flight readbacks (issued - completed, clamped >= 0)
        uint64_t pending_high_water = 0;   // peak concurrent in-flight readbacks observed
        uint64_t ring_capacity = 0;        // bounded metadata ring capacity
        uint64_t ring_overflows = 0;       // ring slot overwritten while its prior entry was still pending
        uint64_t pending_bytes = 0;        // bytes currently tracked in pending ranges
        uint64_t pending_bytes_high_water = 0;
        uint64_t ranges_evicted = 0;       // oldest pending ranges dropped to enforce memory bounds
        uint64_t parked_overflows = 0;     // oldest parked signals released/dropped at max_parked_signals
        uint64_t timed_out_releases = 0;   // parked signals released after timeout (when release_on_timeout is on)
        uint64_t abandoned = 0;            // read-backs written off by timed-out releases (total)
        uint64_t abandoned_outstanding = 0;  // written off and still not reported by the consumer
        uint64_t release_after_ms = 0;     // release timeout (0: release_on_timeout off)
        uint64_t clamped_ranges = 0;       // readback guest ranges clamped to prevent VA + bytes overflow
        bool per_seq = false;              // the consumer reports seqs (completion matched per seq)
        uint64_t reported_ahead = 0;       // counted completions not yet done because an earlier seq is outstanding
        uint64_t evicted_held = 0;         // evicted ranges whose completion stays alive until their seq is done
        std::array<uint64_t, kKindCount> issued_by_kind{};
        std::array<uint64_t, kKindCount> completed_by_kind{};
        std::array<uint64_t, kKindCount> bytes_by_kind{};
        // Non-blocking speculative readbacks (dedicated DoneBlock; never park guest fences, #2419).
        uint64_t nonblocking_issued = 0;
        uint64_t nonblocking_completed = 0;
        uint64_t nonblocking_in_flight = 0;
        uint64_t nonblocking_in_flight_high_water = 0;
        uint64_t nonblocking_evicted = 0;
        // Speculative compute-texture read-back dedup / throttle (compute_readback_dedup.h).
        uint64_t compute_acquired = 0;
        uint64_t compute_acquired_bytes = 0;
        uint64_t compute_skipped_same_present = 0;
        uint64_t compute_skipped_in_flight = 0;
        uint64_t compute_skipped_interval = 0;
        uint64_t compute_skipped_budget = 0;
        // Hold attribution (#2419): parked signals released once their read-backs landed (timed-out
        // releases excluded), how long they were held, and the kind of the read-back each waited for
        // last (`held_*_by_kind`). `held_waited*`: those whose fence had a guest waiter (an event set
        // with SetEventOnCompletion or a blocking wait) at release (note_held_release).
        uint64_t held_released = 0;
        uint64_t held_ms_total = 0;
        uint64_t held_ms_max = 0;
        uint64_t held_waited = 0;
        uint64_t held_waited_ms = 0;
        std::array<uint64_t, kKindCount> held_by_kind{};
        std::array<uint64_t, kKindCount> held_ms_by_kind{};
    };

    // `hold`: park queue signals behind outstanding read-backs (a consumer answers).
    ReadbackGate(bool hold, std::chrono::milliseconds timeout, size_t ring_capacity = kDefaultRingCapacity);
    ~ReadbackGate();
    ReadbackGate(const ReadbackGate&) = delete;
    ReadbackGate& operator=(const ReadbackGate&) = delete;

    // Host address of the DoneBlock (the packets' done_addr); its first u32 is the completion counter.
    uint64_t done_address() const { return reinterpret_cast<uintptr_t>(&state_->done_); }

    // Host address of the separate DoneBlock for non-blocking speculative read-backs (#2419).
    // Uses the exact same DoneBlock wire layout as done_address(), without advancing the
    // fence-blocking `issued` sequence or parking guest CommandQueue::Signal fences.
    uint64_t nonblocking_done_address() const { return reinterpret_cast<uintptr_t>(&state_->nb_done_); }

    // Issues one read-back that will write `bytes` at guest address `guest_va`; returns its 1-based
    // 32-bit sequence number (for packet headers). The range is marked written (guest_window) when
    // it completes. Backward-compatible with 2-argument callers.
    uint32_t issue(uint64_t guest_va, uint64_t bytes, ReadbackKind kind = ReadbackKind::Buffer, uint32_t tag = 0);

    // Issues one typed read-back and returns its full 64-bit monotonic sequence number (wrap-safe).
    uint64_t issue64(uint64_t guest_va, uint64_t bytes, ReadbackKind kind = ReadbackKind::Buffer, uint32_t tag = 0);

    // Like issue(), plus `on_complete`, run once when the consumer has reported this read-back done
    // (delivered or failed: the callback must check what it was given). When `fence_blocking` is
    // true (default), runs in sequence order under the gate's lock (keep it short, never call back
    // into the gate) and holds subsequent CommandQueue::Signal fences until complete. When
    // `fence_blocking` is false, routes to the non-blocking DoneBlock (`nonblocking_done_address()`)
    // and never parks guest fences.
    uint32_t issue_with_completion(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                   std::function<void()> on_complete, bool fence_blocking = true);

    // Non-blocking speculative read-back API (#2419): allocates a ticket on the dedicated
    // non-blocking DoneBlock (`nonblocking_done_address()`) and runs `on_complete` outside the
    // gate's lock once the consumer finishes `mapAsync` — 100% lossless retiling into guest memory
    // without ever advancing the fence-blocking `issued` sequence or parking guest fences.
    uint32_t issue_nonblocking_with_completion(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                               std::function<void()> on_complete);
    uint32_t issue_nonblocking_with_completion(std::function<void()> on_complete,
                                               ReadbackKind kind = ReadbackKind::SpeculativeComputeTexture,
                                               uint32_t tag = 0);
    uint64_t issue_nonblocking64_with_completion(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                                 std::function<void()> on_complete);

    // Non-blocking completion queries and explicit drain for speculative read-backs (#2419).
    bool is_nonblocking_complete(uint64_t seq) const;
    bool try_poll_nonblocking(uint64_t seq);
    size_t poll_nonblocking();

    // Per-device deduplicator for speculative compute-written texture read-backs (#2419).
    ComputeReadbackDedup& compute_dedup() { return state_->compute_dedup_; }
    const ComputeReadbackDedup& compute_dedup() const { return state_->compute_dedup_; }

    // Convenience typed issuers for non-blocking occlusion queries, GPU pass timestamps, and
    // compute readbacks (auto-exposure / GPU culling).
    ReadbackSlot issue_occlusion_query(uint64_t guest_va, uint64_t bytes = 8, uint32_t query_index = 0);
    ReadbackSlot issue_timestamp_query(uint64_t guest_va, uint64_t bytes = 8, uint32_t pass_id = 0);
    ReadbackSlot issue_compute_readback(uint64_t guest_va, uint64_t bytes, uint32_t tag = 0);

    // Non-blocking completion check for a 64-bit sequence number (0 is trivially complete).
    // Never blocks or stalls the caller.
    bool is_complete(uint64_t seq) const;

    // Non-blocking poll for a specific readback slot: advances completion tracking, marks newly
    // completed guest-window ranges written, and returns true if `seq` has completed. If `out` is
    // non-null, fills it with the slot metadata (when still resident in the ring, or a summary
    // with `seq` and `completed` if overwritten).
    bool try_poll_slot(uint64_t seq, ReadbackSlot* out = nullptr);

    // Bounded wait for `seq` up to `max_wait` (falls back to non-blocking `try_poll_slot` when
    // max_wait <= 0). Immediately returns false for unissued `seq > issued` without blocking.
    bool wait_for_slot(uint64_t seq, std::chrono::milliseconds max_wait, ReadbackSlot* out = nullptr);

    // When enabled (e.g. on Wasm64 where a stalled/lost GPU worker must not hang the guest render
    // thread forever), parked signals held longer than `after` (<= 0: the diagnostic `timeout`) are
    // released after logging, writing off the read-backs they waited for. Default is false
    // (diagnostic-only timeout).
    void set_release_on_timeout(bool enabled, std::chrono::milliseconds after = std::chrono::milliseconds(0));
    bool release_on_timeout() const;

    // Configures bounded pending-range count, pending byte budget, and parked signal cap
    // (0 restores the safe default for that parameter).
    void set_limits(size_t max_pending_ranges, uint64_t max_pending_bytes, size_t max_parked_signals);

    // Resets sequence counters, ring metadata, pending ranges, and parked signals safely without
    // deadlocking re-entrant callback destructors. When `release_parked` is true, parked signal
    // callbacks are invoked in FIFO order outside the gate's lock (e.g. device-lost recovery).
    // Returns the number of parked signals cleared/released.
    size_t reset(bool release_parked = false);

    // Non-blocking drain of newly completed slots in FIFO order (up to `max_slots`, 0 = all
    // available). Advances completion tracking first and never blocks.
    size_t drain_completed_slots(std::vector<ReadbackSlot>* out = nullptr, size_t max_slots = 0);

    // Non-blocking counts of currently pending and total completed readbacks (64-bit wrap-safe).
    uint64_t pending_count() const;
    uint64_t completed_count() const;
    size_t ring_capacity() const { return state_->ring_capacity_; }

    // Non-blocking per-seq completion queries for targeted per-queue fence parking (#2419).
    // `has_pending_up_to(seq)` returns true if any issued read-back <= `seq` has not yet been
    // completed (or written off by timeout release). Returns false for seq == 0.
    bool has_pending_up_to(uint64_t seq) const;
    // Returns true if the specific sequence number `seq` has been reported in DoneBlock::slots
    // (per-seq mode) or covered by the completion counter (count-only mode), even when an earlier
    // seq is still in flight. Returns true for seq == 0 and false for unissued seq > issued.
    bool is_seq_reported(uint64_t seq) const;

    // Optional consumer hint: wakes the background poller immediately with minimum latency.
    void notify();

    // A queue signal. If read-backs are outstanding or signals are already held, `release` is
    // parked (run later by poll / the poller thread, in order) and true is returned; otherwise false
    // and the caller signals now.
    bool park(std::function<void()> release);

    // Targeted per-queue signal parking (#2419): parks `release` only if read-backs up to
    // `required_seq` are still pending (independent of higher-seq read-backs or other queues'
    // parked signals). Returns false (caller signals immediately) if `required_seq == 0`, `!hold_`,
    // or all read-backs <= `required_seq` are already complete. When parked, `poll()` / the poller
    // releases this entry as soon as all seqs <= `required_seq` are completed (or written off),
    // without head-of-line blocking behind entries that require a higher sequence number.
    bool park_for_seq(std::function<void()> release, uint64_t required_seq);

    // Releases the parked signals whose read-backs completed (or logs diagnostic timeouts); returns
    // how many signals were released. Never blocks.
    size_t poll();

    Stats stats() const;

    // Hold attribution (#2419): a parked signal's release reports whether its fence had a guest waiter
    // then and how long it was parked. Lock-free; safe from a release callback.
    void note_held_release(bool waited, std::chrono::steady_clock::duration held);

    // #2419: logs the cumulative hold stats as one `[rb_hold] {...}` line at most every `every`
    // (from the poller; <= 0: off).
    void set_hold_trace(std::chrono::milliseconds every);

    // Test helper: seeds the internal 64-bit sequence and 32-bit atomic counter (only when no
    // readbacks or signals are pending) so 32-bit wraparound can be exercised deterministically.
    bool seed_sequence_for_testing(uint64_t base_seq);

    // Test helpers: inspect poller liveness and override its idle-retirement timeout (<= 0 resets).
    bool poller_running_for_tests() const;
    void set_poller_idle_retire_timeout_for_tests(std::chrono::milliseconds timeout);

private:
    struct Parked {
        uint64_t needed = 0;  // completion count / seq watermark that releases it
        std::chrono::steady_clock::time_point at;
        std::function<void()> release;
        bool warned = false;
        bool targeted = false;  // true for park_for_seq: releases independently of higher-seq parked signals
    };
    struct PendingRange {
        uint64_t seq = 0;
        uint64_t va = 0;
        uint64_t bytes = 0;
        ReadbackKind kind = ReadbackKind::Buffer;
        uint32_t tag = 0;
        std::function<void()> on_complete;
    };
    struct ReadyNonBlocking {
        uint64_t va = 0;
        size_t clamped_bytes = 0;
        std::function<void()> on_complete;
    };
    // Shared state outlives ReadbackGate if destruction occurs on the poller thread from inside a
    // parked callback (avoids self-join std::terminate() and post-callback UAF).
    struct State {
        const std::chrono::milliseconds timeout_;
        const size_t ring_capacity_;
        const bool hold_;
        alignas(8) DoneBlock done_;
        alignas(8) DoneBlock nb_done_;
        // Lock-free mirrors of hot idle-check state (updated under mutex_, read on park/poll/is_complete).
        std::atomic<uint64_t> fast_issued_{0};
        std::atomic<uint64_t> fast_reconciled_{0};
        std::atomic<uint64_t> fast_parked_or_releasing_{0};
        std::atomic<uint32_t> fast_done_last_{0};
        std::atomic<uint64_t> fast_nb_in_flight_{0};
        std::atomic<uint32_t> fast_nb_done_last_{0};
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        bool stop_ = false;
        bool poller_running_ = false;
        bool release_on_timeout_ = false;
        bool per_seq_ = false;     // latched once the consumer set done_.consumer_reports_seq
        bool nb_per_seq_ = false;  // latched once the consumer set nb_done_.consumer_reports_seq
        std::chrono::milliseconds release_after_{0};
        // Highest seq written off by a timed-out release: signals waiting only for read-backs up to
        // it are released without the consumer's report (effective_done_locked). Never frees a range.
        uint64_t abandoned_to_ = 0;
        uint64_t abandoned_ = 0;
        std::chrono::milliseconds poller_idle_retire_timeout_{kDefaultPollerIdleRetireTimeout};
        uint64_t poller_timeout_gen_ = 0;
        uint64_t reset_gen_ = 0;
        bool releasing_ = false;
        std::thread::id releasing_thread_{};
        uint64_t wake_gen_ = 0;
        uint64_t issued_ = 0;
        uint64_t bytes_ = 0;
        uint64_t seen_ = 0;           // completions whose ranges were marked written
        uint64_t reported_seen_ = 0;  // consumer completions already counted
        uint64_t done_wraps_ = 0;     // high 32 bits of the u32 counter
        uint32_t done_last_ = 0;
        // Non-blocking speculative read-back tracking (#2419).
        uint64_t nb_issued_ = 0;
        uint64_t nb_completed_ = 0;
        uint64_t nb_reported_seen_ = 0;
        uint64_t nb_completed_prefix_ = 0;
        uint64_t nb_done_wraps_ = 0;
        uint32_t nb_done_last_ = 0;
        uint64_t nb_in_flight_high_water_ = 0;
        uint64_t nb_pending_bytes_ = 0;
        uint64_t nb_evicted_ = 0;
        uint64_t timeouts_ = 0;
        uint64_t signals_held_ = 0;
        uint64_t pending_high_water_ = 0;
        uint64_t ring_overflows_ = 0;
        uint64_t pending_bytes_ = 0;
        uint64_t pending_bytes_high_water_ = 0;
        uint64_t ranges_evicted_ = 0;
        uint64_t parked_overflows_ = 0;
        uint64_t timed_out_releases_ = 0;
        uint64_t clamped_ranges_ = 0;
        size_t max_pending_ranges_ = kMinMaxPendingRanges;
        uint64_t max_pending_bytes_ = kDefaultMaxPendingBytes;
        size_t max_parked_signals_ = kDefaultMaxParkedSignals;
        std::array<uint64_t, kKindCount> issued_by_kind_{};
        std::array<uint64_t, kKindCount> completed_by_kind_{};
        std::array<uint64_t, kKindCount> bytes_by_kind_{};
        ReadbackHoldTracker hold_trace_;
        std::vector<ReadbackSlot> ring_;            // fixed-size metadata ring indexed by seq % ring_capacity_
        std::deque<PendingRange> ranges_;           // issued, not yet marked written
        // Ranges evicted while their read-back is still in flight (per-seq mode): their completion
        // owns the scratch the consumer may still write, so it is kept (never run) until seq is done.
        std::deque<PendingRange> evicted_live_;
        std::deque<PendingRange> nb_ranges_;        // non-blocking readbacks awaiting completion
        std::deque<PendingRange> nb_evicted_live_;  // evicted non-blocking scratch kept alive in per-seq mode
        uint64_t evicted_held_ = 0;
        std::vector<ReadbackSlot> completed_ring_;  // fixed-size circular FIFO for drain_completed_slots
        size_t completed_head_ = 0;
        size_t completed_count_ = 0;
        std::deque<Parked> parked_;
        ComputeReadbackDedup compute_dedup_;

        State(bool hold, std::chrono::milliseconds timeout, size_t ring_capacity)
            : timeout_(timeout),
              ring_capacity_(ring_capacity),
              hold_(hold),
              max_pending_ranges_(std::max(ring_capacity * 4u, kMinMaxPendingRanges)),
              ring_(ring_capacity),
              completed_ring_(ring_capacity) {}
    };
    static void sync_parked_atomic_locked(State& st) noexcept {
        st.fast_parked_or_releasing_.store(
            static_cast<uint64_t>(st.parked_.size()) + (st.releasing_ ? 1ull : 0ull),
            std::memory_order_release);
    }
    static uint64_t peek_completed_locked(const State& st);
    // True when `seq` (1-based) has been reported by the consumer in DoneBlock::slots (per-seq
    // mode) or covered by the completion counter (count-only mode).
    static bool is_seq_reported_locked(const State& st, uint64_t seq);
    // Highest seq such that it and every seq before it were reported in the per-seq slots.
    static uint64_t seq_prefix_locked(const State& st, uint64_t from);
    static void reset_seq_slots_locked(DoneBlock& block, uint64_t base_seq);
    static void wake_poller(State& st) noexcept;
    static uint64_t completed_locked(State& st);
    static void collect_completed_nonblocking_locked(State& st,
                                                     std::vector<ReadyNonBlocking>& ready,
                                                     std::vector<PendingRange>& expired_evicted);
    static void run_nonblocking_completions(std::vector<ReadyNonBlocking>& ready);
    static size_t poll_nonblocking_state(State& st);
    // The consumer's `done`, or the write-off watermark when that is higher: what a signal's release
    // is decided against. Never used to complete ranges.
    static uint64_t effective_done_locked(State& st, uint64_t done);
    static size_t poll_state(State& st);
    static Stats stats_locked(const State& st);
    static void maybe_log_hold_trace(State& st);
    // Ensures a live poller thread is running. Returns any previously retired poller thread handle
    // so the caller can join it outside state_->mutex_.
    std::thread start_poller_locked();
    ReadbackSlot issue_slot_impl(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                 std::function<void()> on_complete = {});
    uint64_t issue_nonblocking_impl(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                    std::function<void()> on_complete);

    const bool hold_;
    std::shared_ptr<State> state_;
    std::thread poller_;
};

// Issues one non-retile command-list read-back packet and patches its seq (and done_addr /
// non-blocking header flag when `nonblocking` is true). Returns the 64-bit blocking seq, or 0
// when issued on the non-blocking DoneBlock (#2419).
inline uint64_t issue_command_list_readback(ReadbackGate& gate, CommandEncoder& encoder, size_t seq_offset,
                                            size_t done_offset, uint64_t guest_va, uint64_t bytes, ReadbackKind kind,
                                            bool nonblocking) {
    if (nonblocking) {
        const uint64_t nb_done = gate.nonblocking_done_address();
        encoder.patch(done_offset, &nb_done, sizeof(nb_done));
        const uint16_t nb_flag = kGpuPacketFlagNonBlockingReadback;
        encoder.patch(seq_offset - sizeof(GpuPacketHeader) + offsetof(GpuPacketHeader, flags), &nb_flag,
                      sizeof(nb_flag));
        const uint32_t seq = gate.issue_nonblocking_with_completion(guest_va, bytes, kind, 0, {});
        encoder.patch(seq_offset, &seq, sizeof(seq));
        return 0;
    }
    const uint64_t seq64 = gate.issue64(guest_va, bytes, kind);
    const uint32_t seq = static_cast<uint32_t>(seq64);
    encoder.patch(seq_offset, &seq, sizeof(seq));
    return seq64;
}

// The gate's counters and ring positions as a JSON object (runtime diagnostics / boot report).
std::string readback_stats_json(const ReadbackGate::Stats& s);

}  // namespace playgta6::gpu::d3d12_guest
