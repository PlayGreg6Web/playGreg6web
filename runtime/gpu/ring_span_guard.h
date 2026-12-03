#pragma once

// Root-constant ring reuse inside one executor span (#2419).
//
// The web executor applies every WriteBuffer of a span (the work between two queue submits: a
// Present, a read-back flush or a submit split) to its buffers before the span's passes run. Root
// constants, ExecuteIndirect clamp params and constant chunks live in one ring
// (StateBridgeDevice::allocate_root_constants); when a span reuses a ring offset, the later write
// lands before the passes that read the earlier one, which then see another command's values (a
// clamp reading another kind's params gave garbage draw args and DXGI_ERROR_DEVICE_HUNG).
//
// The ring counts its laps (one per wrap). Within one lap every offset is handed out once, so a span
// whose writes all come from one lap never reuses an offset. Each recorded command list carries the
// laps it allocated in (RingLapRange); at submission RingSpanGuard ends the span (the producer emits
// kGpuOpcodeSubmitSplit) before a list whose laps differ from the span's. A list that itself
// straddles a wrap cannot be split; it is counted (its own offsets collide only past a full ring).

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace playgta6::gpu {

struct RingLapRange {
    uint64_t lo = ~uint64_t{0};
    uint64_t hi = 0;

    bool empty() const noexcept { return lo > hi; }
    void add(uint64_t lap) noexcept {
        lo = std::min(lo, lap);
        hi = std::max(hi, lap);
    }
    void add(const RingLapRange& r) noexcept {
        if (!r.empty()) {
            add(r.lo);
            add(r.hi);
        }
    }
};

struct RingSpanStats {
    uint64_t spans = 0;           // spans that wrote the ring (ended by end_span or a split)
    uint64_t splits = 0;          // spans ended early: each one a ring reuse the span would have had
    uint64_t straddling_lists = 0;  // lists that wrapped the ring themselves (not splittable)
    uint64_t max_span_laps = 0;   // most laps one span would have mixed without the splits
};

class RingSpanGuard {
public:
    // Called with each list's laps in submission order. True when the span must end before the
    // list (the caller emits the split); the list then starts the next span.
    bool admit(const RingLapRange& list) noexcept {
        if (list.empty()) {
            return false;
        }
        if (list.hi != list.lo) {
            ++stats_.straddling_lists;
        }
        if (span_.empty()) {
            span_ = list;
            stats_.max_span_laps = std::max(stats_.max_span_laps, list.hi - list.lo + 1);
            return false;
        }
        RingLapRange merged = span_;
        merged.add(list);
        stats_.max_span_laps = std::max(stats_.max_span_laps, merged.hi - merged.lo + 1);
        if (merged.lo == merged.hi) {
            return false;
        }
        ++stats_.splits;
        ++stats_.spans;
        span_ = list;
        // A span mixes laps only when one list straddles a wrap on its own.
        assert(span_.lo == span_.hi || span_.hi - span_.lo == 1);
        return true;
    }

    // The executor submitted (Present): the next list starts a fresh span.
    void end_span() noexcept {
        if (!span_.empty()) {
            ++stats_.spans;
        }
        span_ = {};
    }

    const RingSpanStats& stats() const noexcept { return stats_; }

private:
    RingLapRange span_{};
    RingSpanStats stats_{};
};

}  // namespace playgta6::gpu
