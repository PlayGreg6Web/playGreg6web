#pragma once

// GPU -> CPU read-back hold attribution, periodic `[rb_hold]` logging, JSON formatting,
// and read-back kind classification / bitmask helpers (#2419).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::d3d12_guest {

// Categorises GPU -> CPU readbacks tracked in the readback gate and hold attribution stats.
enum class ReadbackKind : uint8_t {
    Buffer = 0,
    Texture = 1,
    OcclusionQuery = 2,
    TimestampQuery = 3,
    ComputeReadback = 4,
    SpeculativeComputeTexture = 5,
    InternalDiagnostic = 6,
    Other = 7,
    Count = 8,
    // Descriptive aliases matching D3D12 guest operations:
    GuestCopyBuffer = Buffer,
    GuestCopyTexture = Texture,
    GuestResolveQuery = OcclusionQuery,
};

inline constexpr size_t kReadbackKindCount = static_cast<size_t>(ReadbackKind::Count);

inline constexpr bool readback_kind_in_mask(uint32_t mask, ReadbackKind kind) noexcept {
    const uint32_t bit = static_cast<uint32_t>(kind);
    return bit < 32u && (mask & (1u << bit)) != 0;
}

// D3D12_QUERY_TYPE: 0/1 occlusion, 2 timestamp, others (pipeline / stream-out statistics).
inline constexpr ReadbackKind readback_kind_for_query_type(uint32_t query_type) noexcept {
    return query_type <= 1u   ? ReadbackKind::OcclusionQuery
           : query_type == 2u ? ReadbackKind::TimestampQuery
                              : ReadbackKind::Other;
}

inline constexpr size_t readback_done_offset(GpuOpcode opcode, size_t seq_offset) noexcept {
    return seq_offset + (opcode == GpuOpcode::ReadbackTexture ? offsetof(GpuReadbackTexturePayload, done_addr)
                                                              : offsetof(GpuReadbackBufferPayload, done_addr));
}

// Hold attribution and periodic `[rb_hold]` trace gate owned by ReadbackGate::State (#2419).
struct ReadbackHoldTracker {
    uint64_t held_released = 0;
    uint64_t held_us_total = 0;
    uint64_t held_us_max = 0;
    std::array<uint64_t, kReadbackKindCount> held_by_kind{};
    std::array<uint64_t, kReadbackKindCount> held_us_by_kind{};
    std::atomic<uint64_t> held_waited{0};
    std::atomic<uint64_t> held_waited_us{0};
    std::atomic<int64_t> hold_trace_every_ms{0};
    std::atomic<int64_t> hold_trace_next_ns{0};

    void record_release_locked(std::chrono::steady_clock::time_point now,
                               std::chrono::steady_clock::time_point parked_at,
                               size_t held_kind) noexcept {
        const uint64_t held_us = static_cast<uint64_t>(std::max<int64_t>(
            0, std::chrono::duration_cast<std::chrono::microseconds>(now - parked_at).count()));
        const size_t idx = held_kind < kReadbackKindCount ? held_kind : static_cast<size_t>(ReadbackKind::Other);
        ++held_released;
        held_us_total += held_us;
        held_us_max = std::max(held_us_max, held_us);
        ++held_by_kind[idx];
        held_us_by_kind[idx] += held_us;
    }

    void note_held_release(bool waited, std::chrono::steady_clock::duration held) noexcept {
        if (!waited) {
            return;
        }
        const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(held).count();
        held_waited.fetch_add(1, std::memory_order_relaxed);
        held_waited_us.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, us)), std::memory_order_relaxed);
    }

    void set_hold_trace(std::chrono::milliseconds every) noexcept {
        hold_trace_every_ms.store(std::max<int64_t>(0, every.count()), std::memory_order_relaxed);
        hold_trace_next_ns.store(0, std::memory_order_relaxed);
    }

    bool try_take_trace_slot() noexcept {
        const int64_t every_ms = hold_trace_every_ms.load(std::memory_order_relaxed);
        if (every_ms <= 0) {
            return false;
        }
        const int64_t now_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        int64_t next = hold_trace_next_ns.load(std::memory_order_relaxed);
        if (next == 0) {
            hold_trace_next_ns.compare_exchange_strong(next, now_ns + every_ms * 1000000, std::memory_order_relaxed);
            return false;
        }
        return now_ns >= next &&
               hold_trace_next_ns.compare_exchange_strong(next, now_ns + every_ms * 1000000, std::memory_order_relaxed);
    }

    template <typename StatsT>
    void copy_to_stats_locked(StatsT& s) const noexcept {
        s.held_released = held_released;
        s.held_ms_total = held_us_total / 1000u;
        s.held_ms_max = held_us_max / 1000u;
        s.held_waited = held_waited.load(std::memory_order_relaxed);
        s.held_waited_ms = held_waited_us.load(std::memory_order_relaxed) / 1000u;
        s.held_by_kind = held_by_kind;
        for (size_t i = 0; i < kReadbackKindCount; ++i) {
            s.held_ms_by_kind[i] = held_us_by_kind[i] / 1000u;
        }
    }
};

template <typename StatsT>
inline std::string format_readback_stats_json(const StatsT& s) {
    std::string out;
    out.reserve(960);
    auto field = [&out](const char* name, uint64_t v) {
        if (out.size() > 1) {
            out.push_back(',');
        }
        out.push_back('"');
        out.append(name);
        out.append("\":");
        out.append(std::to_string(v));
    };
    out.push_back('{');
    field("issued", s.issued);
    field("completed", s.completed);
    field("pending", s.pending);
    field("pending_high_water", s.pending_high_water);
    field("bytes", s.bytes);
    field("signals_held", s.signals_held);
    field("signals_pending", s.signals_pending);
    field("timeouts", s.timeouts);
    field("readback_timeouts_released", s.timed_out_releases);
    field("abandoned", s.abandoned);
    field("abandoned_outstanding", s.abandoned_outstanding);
    field("release_after_ms", s.release_after_ms);
    field("ring_capacity", s.ring_capacity);
    field("ring_issue_slot", s.ring_capacity != 0 ? s.issued % s.ring_capacity : 0u);
    field("ring_done_slot", s.ring_capacity != 0 ? s.completed % s.ring_capacity : 0u);
    field("ring_overflows", s.ring_overflows);
    field("ranges_evicted", s.ranges_evicted);
    field("parked_overflows", s.parked_overflows);
    field("nonblocking_issued", s.nonblocking_issued);
    field("nonblocking_completed", s.nonblocking_completed);
    field("nonblocking_in_flight", s.nonblocking_in_flight);
    field("nonblocking_in_flight_high_water", s.nonblocking_in_flight_high_water);
    field("nonblocking_evicted", s.nonblocking_evicted);
    field("compute_acquired", s.compute_acquired);
    field("compute_acquired_bytes", s.compute_acquired_bytes);
    field("compute_skipped_same_present", s.compute_skipped_same_present);
    field("compute_skipped_in_flight", s.compute_skipped_in_flight);
    field("compute_skipped_interval", s.compute_skipped_interval);
    field("compute_skipped_budget", s.compute_skipped_budget);
    field("held_released", s.held_released);
    field("held_ms_total", s.held_ms_total);
    field("held_ms_max", s.held_ms_max);
    field("held_waited", s.held_waited);
    field("held_waited_ms", s.held_waited_ms);
    // Per ReadbackKind (index = enum value): Buffer, Texture, OcclusionQuery, TimestampQuery, ...
    auto array = [&out](const char* name, const std::array<uint64_t, kReadbackKindCount>& v) {
        out.append(",\"");
        out.append(name);
        out.append("\":[");
        for (size_t i = 0; i < v.size(); ++i) {
            if (i != 0) {
                out.push_back(',');
            }
            out.append(std::to_string(v[i]));
        }
        out.push_back(']');
    };
    array("issued_by_kind", s.issued_by_kind);
    array("bytes_by_kind", s.bytes_by_kind);
    array("held_by_kind", s.held_by_kind);
    array("held_ms_by_kind", s.held_ms_by_kind);
    out.append(",\"holding\":");
    out.append(s.holding ? "true" : "false");
    out.push_back('}');
    return out;
}

}  // namespace playgta6::gpu::d3d12_guest
