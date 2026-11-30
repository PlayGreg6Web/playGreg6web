#pragma once

// Where a frame's wall time goes, per frame-time phase (the boot report's `frame_breakdown`, next to
// `frame_times`): at every present the present thread hands in cumulative counters (its CPU time,
// its ThreadSpan totals, the process CPU time, the live executor's busy time and the bytes
// submitted); the deltas since the previous present are summed into that frame's phase (draws per
// frame, FrameTimeStats::phase_for_draws) and reported as per-frame means. A present from a
// different thread than the previous one only re-bases (its deltas would mix two threads' clocks).
//
// Read it as: wall = present-thread CPU (guest code + our D3D12 layer's CPU) + blocked spans + the
// off-CPU part of the D3D12 spans (`d3d_off_cpu_ms`: blocking inside our layer no span names) + the
// rest (`off_cpu_other_ms`: preempted, or blocked somewhere no span covers, such as file reads). The
// process CPU and the executor time are whole-process / executor-thread totals over the same gap.
// `executor_split_ms` divides the executor time (encode = command encoding + queue submit, bind groups /
// textures = their creation, events = callbacks after each batch, other = the rest of packet dispatch);
// `gpu_ms` is the timestamp-query GPU time of the passes whose results arrived in the gap (it lags the
// frame that ran them by the map latency, so it is exact as a mean over a phase, not per frame).

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/frame_time_hist.h"
#include "os/thread_spans.h"

namespace playgta6::gpu {

struct FrameSample {
    uint64_t thread_key = 0;       // the presenting host thread
    uint64_t thread_cpu_ns = 0;    // that thread's CPU time
    os::ThreadSpanTotals spans;    // that thread's span totals
    uint64_t process_cpu_ns = 0;   // all threads of the process
    uint64_t executor_ns = 0;      // live executor: time inside execute() on its thread
    uint64_t executor_encode_ns = 0;       // ... of it: command encoding + queue submit
    uint64_t executor_bind_groups_ns = 0;  // ... bind group creation
    uint64_t executor_textures_ns = 0;     // ... texture creation
    uint64_t executor_events_ns = 0;       // ... callbacks / housekeeping after each batch
    uint64_t gpu_ns = 0;           // GPU time of the measured passes (timestamp queries), cumulative
    uint64_t gpu_frames = 0;       // submits whose GPU time was measured
    uint64_t submitted_bytes = 0;  // GPU packet bytes handed to the executor
    uint64_t texture_uploads = 0;  // D3D12 layer texture uploads
    uint64_t resources_created = 0;
    uint64_t bind_groups_created = 0;    // CreateBindGroup2 packets the D3D12 layer's recordings emitted
    uint64_t executor_bind_groups_dawn = 0;    // live executor: Dawn bind groups it created for them
    uint64_t executor_bind_groups_reused = 0;  // ... and the ones it served from its bind group cache
    uint64_t shadow_compared_bytes = 0;  // CPU-visible buffer flush: bytes compared with the shadow
    uint64_t shadow_full_bytes = 0;      // ... of them in whole-buffer comparisons (no write tracking)
};

class FrameBreakdown {
public:
    static constexpr int kSpans = os::kSpanKinds;

    struct Phase {
        uint64_t frames = 0;
        uint64_t wall_ns = 0;
        uint64_t thread_cpu_ns = 0;
        std::array<uint64_t, kSpans> span_ns{};
        std::array<uint64_t, kSpans> span_cpu_ns{};  // CPU kinds
        uint64_t process_cpu_ns = 0;
        uint64_t executor_ns = 0;
        uint64_t executor_encode_ns = 0;
        uint64_t executor_bind_groups_ns = 0;
        uint64_t executor_textures_ns = 0;
        uint64_t executor_events_ns = 0;
        uint64_t gpu_ns = 0;
        uint64_t gpu_frames = 0;
        uint64_t submitted_bytes = 0;
        uint64_t texture_uploads = 0;
        uint64_t resources_created = 0;
        uint64_t bind_groups_created = 0;
        uint64_t executor_bind_groups_dawn = 0;
        uint64_t executor_bind_groups_reused = 0;
        uint64_t shadow_compared_bytes = 0;
        uint64_t shadow_full_bytes = 0;
    };

    // One present ending a gap of `wall_ns` with `draws` draws; `s` holds the cumulative counters now.
    // `end_ms` (the boot clock at this present) also files the frame into its 5 s window.
    void add(uint64_t wall_ns, uint64_t draws, const FrameSample& s, uint64_t end_ms = 0) {
        if (have_prev_ && prev_.thread_key == s.thread_key) {
            Phase d;
            d.frames = 1;
            d.wall_ns = wall_ns;
            d.thread_cpu_ns = sub(s.thread_cpu_ns, prev_.thread_cpu_ns);
            for (int i = 0; i < kSpans; ++i) {
                d.span_ns[i] = sub(s.spans.ns[i], prev_.spans.ns[i]);
                d.span_cpu_ns[i] = sub(s.spans.cpu_ns[i], prev_.spans.cpu_ns[i]);
            }
            d.process_cpu_ns = sub(s.process_cpu_ns, prev_.process_cpu_ns);
            d.executor_ns = sub(s.executor_ns, prev_.executor_ns);
            d.executor_encode_ns = sub(s.executor_encode_ns, prev_.executor_encode_ns);
            d.executor_bind_groups_ns = sub(s.executor_bind_groups_ns, prev_.executor_bind_groups_ns);
            d.executor_textures_ns = sub(s.executor_textures_ns, prev_.executor_textures_ns);
            d.executor_events_ns = sub(s.executor_events_ns, prev_.executor_events_ns);
            d.gpu_ns = sub(s.gpu_ns, prev_.gpu_ns);
            d.gpu_frames = sub(s.gpu_frames, prev_.gpu_frames);
            d.submitted_bytes = sub(s.submitted_bytes, prev_.submitted_bytes);
            d.texture_uploads = sub(s.texture_uploads, prev_.texture_uploads);
            d.resources_created = sub(s.resources_created, prev_.resources_created);
            d.bind_groups_created = sub(s.bind_groups_created, prev_.bind_groups_created);
            d.executor_bind_groups_dawn = sub(s.executor_bind_groups_dawn, prev_.executor_bind_groups_dawn);
            d.executor_bind_groups_reused = sub(s.executor_bind_groups_reused, prev_.executor_bind_groups_reused);
            d.shadow_compared_bytes = sub(s.shadow_compared_bytes, prev_.shadow_compared_bytes);
            d.shadow_full_bytes = sub(s.shadow_full_bytes, prev_.shadow_full_bytes);
            accumulate(phases_[FrameTimeStats::kAll], d);
            accumulate(phases_[FrameTimeStats::phase_for_draws(draws)], d);
            add_window(end_ms, d);
        } else if (have_prev_) {
            ++thread_switches_;
        }
        prev_ = s;
        have_prev_ = true;
    }
    const Phase& phase(int p) const { return phases_[p]; }
    uint64_t thread_switches() const { return thread_switches_; }
    void clear() {
        phases_ = {};
        windows_.clear();
        windows_dropped_ = 0;
        prev_ = {};
        have_prev_ = false;
        thread_switches_ = 0;
    }

    // Per-frame means in ms (bytes in KiB), phases with frames only, then the 5 s windows (`all` only).
    std::string to_json() const {
        std::string o;
        o.reserve(512u + (windows_.size() + FrameTimeStats::kPhaseCount) * 768u);
        char buf[96];
        int n = std::snprintf(buf, sizeof(buf), "{\"unit\": \"mean per frame\", \"present_thread_switches\": %" PRIu64 ", \"phases\": [",
                              thread_switches_);
        if (n > 0) o.append(buf, static_cast<size_t>(n));
        bool first = true;
        for (int p = 0; p < FrameTimeStats::kPhaseCount; ++p) {
            if (phases_[p].frames == 0) continue;
            o.append(first ? "\n    " : ",\n    ");
            append_phase_json(o, FrameTimeStats::phase_name(p), phases_[p]);
            first = false;
        }
        o.append(first ? "]" : "\n  ]");
        n = std::snprintf(buf, sizeof(buf), ", \"window_ms\": %" PRIu64 ", \"windows_dropped\": %" PRIu64 ", \"windows\": [",
                          kWindowMs, windows_dropped_);
        if (n > 0) o.append(buf, static_cast<size_t>(n));
        for (size_t i = 0; i < windows_.size(); ++i) {
            o.append(i ? ",\n    " : "\n    ");
            n = std::snprintf(buf, sizeof(buf), "t%" PRIu64, windows_[i].start_ms);
            append_phase_json(o, std::string_view(buf, static_cast<size_t>(n > 0 ? n : 0)), windows_[i].all);
        }
        o.append(windows_.empty() ? "]}" : "\n  ]}");
        return o;
    }

    static void append_phase_json(std::string& o, std::string_view name, const Phase& s) {
        const double inv_n = 1.0 / static_cast<double>(s.frames);
        const double inv_ms = inv_n * 1e-6;
        uint64_t blocked = 0, d3d_cpu = 0, d3d_off = 0;
        for (int i = 0; i < kSpans; ++i) {
            if (os::span_kind_is_cpu(static_cast<os::SpanKind>(i))) {
                d3d_cpu += s.span_cpu_ns[i];
                d3d_off += sub(s.span_ns[i], s.span_cpu_ns[i]);
            } else {
                blocked += s.span_ns[i];
            }
        }
        const uint64_t accounted = s.thread_cpu_ns + blocked + d3d_off;
        char buf[1024];
        o.append("{\"name\": \"");
        o.append(name);
        int n = std::snprintf(
            buf, sizeof(buf),
            "\", \"frames\": %" PRIu64
            ", \"wall_ms\": %.3f, \"present_thread_cpu_ms\": %.3f, \"guest_code_cpu_ms\": %.3f, \"d3d_cpu_ms\": %.3f"
            ", \"blocked_ms\": %.3f, \"d3d_off_cpu_ms\": %.3f, \"off_cpu_other_ms\": %.3f, \"spans_ms\": {",
            s.frames, static_cast<double>(s.wall_ns) * inv_ms, static_cast<double>(s.thread_cpu_ns) * inv_ms,
            static_cast<double>(sub(s.thread_cpu_ns, d3d_cpu)) * inv_ms, static_cast<double>(d3d_cpu) * inv_ms,
            static_cast<double>(blocked) * inv_ms, static_cast<double>(d3d_off) * inv_ms,
            static_cast<double>(sub(s.wall_ns, accounted)) * inv_ms);
        if (n > 0) o.append(buf, static_cast<size_t>(n));
        for (int i = 0; i < kSpans; ++i) {
            o.append(i ? ", \"" : "\"");
            o.append(os::span_kind_name(static_cast<os::SpanKind>(i)));
            n = std::snprintf(buf, sizeof(buf), "\": %.3f", static_cast<double>(s.span_ns[i]) * inv_ms);
            if (n > 0) o.append(buf, static_cast<size_t>(n));
        }
        o.append("}, \"spans_cpu_ms\": {");
        bool first_cpu = true;
        for (int i = 0; i < kSpans; ++i) {
            if (!os::span_kind_is_cpu(static_cast<os::SpanKind>(i))) continue;
            o.append(first_cpu ? "\"" : ", \"");
            o.append(os::span_kind_name(static_cast<os::SpanKind>(i)));
            n = std::snprintf(buf, sizeof(buf), "\": %.3f", static_cast<double>(s.span_cpu_ns[i]) * inv_ms);
            if (n > 0) o.append(buf, static_cast<size_t>(n));
            first_cpu = false;
        }
        const uint64_t split_sum =
            s.executor_encode_ns + s.executor_bind_groups_ns + s.executor_textures_ns + s.executor_events_ns;
        n = std::snprintf(
            buf, sizeof(buf),
            "}, \"process_cpu_ms\": %.3f, \"executor_ms\": %.3f"
            ", \"executor_split_ms\": {\"encode\": %.3f, \"bind_groups\": %.3f, \"textures\": %.3f"
            ", \"events\": %.3f, \"other\": %.3f}, \"gpu_ms\": %.3f, \"gpu_measured_submits\": %.3f"
            ", \"submitted_kib\": %.3f, \"texture_uploads\": %.3f, \"resources_created\": %.3f"
            ", \"bind_groups_created\": %.3f, \"executor_bind_groups_dawn\": %.3f, \"executor_bind_groups_reused\": %.3f"
            ", \"shadow_compared_mib\": %.3f, \"shadow_full_mib\": %.3f}",
            static_cast<double>(s.process_cpu_ns) * inv_ms, static_cast<double>(s.executor_ns) * inv_ms,
            static_cast<double>(s.executor_encode_ns) * inv_ms,
            static_cast<double>(s.executor_bind_groups_ns) * inv_ms,
            static_cast<double>(s.executor_textures_ns) * inv_ms, static_cast<double>(s.executor_events_ns) * inv_ms,
            static_cast<double>(sub(s.executor_ns, split_sum)) * inv_ms, static_cast<double>(s.gpu_ns) * inv_ms,
            static_cast<double>(s.gpu_frames) * inv_n, static_cast<double>(s.submitted_bytes) * (inv_n / 1024.0),
            static_cast<double>(s.texture_uploads) * inv_n, static_cast<double>(s.resources_created) * inv_n,
            static_cast<double>(s.bind_groups_created) * inv_n, static_cast<double>(s.executor_bind_groups_dawn) * inv_n,
            static_cast<double>(s.executor_bind_groups_reused) * inv_n,
            static_cast<double>(s.shadow_compared_bytes) * (inv_n / 1048576.0),
            static_cast<double>(s.shadow_full_bytes) * (inv_n / 1048576.0));
        if (n > 0) o.append(buf, static_cast<size_t>(n));
    }

    static std::string phase_json(const std::string& name, const Phase& s) {
        std::string o;
        o.reserve(768u);
        append_phase_json(o, name, s);
        return o;
    }

private:
    static uint64_t sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }
    static void accumulate(Phase& p, const Phase& d) {
        p.frames += d.frames;
        p.wall_ns += d.wall_ns;
        p.thread_cpu_ns += d.thread_cpu_ns;
        for (int i = 0; i < kSpans; ++i) {
            p.span_ns[i] += d.span_ns[i];
            p.span_cpu_ns[i] += d.span_cpu_ns[i];
        }
        p.process_cpu_ns += d.process_cpu_ns;
        p.executor_ns += d.executor_ns;
        p.executor_encode_ns += d.executor_encode_ns;
        p.executor_bind_groups_ns += d.executor_bind_groups_ns;
        p.executor_textures_ns += d.executor_textures_ns;
        p.executor_events_ns += d.executor_events_ns;
        p.gpu_ns += d.gpu_ns;
        p.gpu_frames += d.gpu_frames;
        p.submitted_bytes += d.submitted_bytes;
        p.texture_uploads += d.texture_uploads;
        p.resources_created += d.resources_created;
        p.bind_groups_created += d.bind_groups_created;
        p.executor_bind_groups_dawn += d.executor_bind_groups_dawn;
        p.executor_bind_groups_reused += d.executor_bind_groups_reused;
        p.shadow_compared_bytes += d.shadow_compared_bytes;
        p.shadow_full_bytes += d.shadow_full_bytes;
    }

    void add_window(uint64_t end_ms, const Phase& d) {
        const uint64_t start = end_ms / kWindowMs * kWindowMs;
        if (windows_.empty() || windows_.back().start_ms != start) {
            if (windows_.size() >= kMaxWindows) {
                ++windows_dropped_;
                return;
            }
            if (windows_.empty()) {
                windows_.reserve(16);
            }
            windows_.push_back({start, {}});
        }
        accumulate(windows_.back().all, d);
    }

public:
    static constexpr uint64_t kWindowMs = 5000;
    static constexpr size_t kMaxWindows = 120;  // 10 minutes
    struct Window {
        uint64_t start_ms = 0;
        Phase all;
    };
    const std::vector<Window>& windows() const { return windows_; }

private:
    std::array<Phase, FrameTimeStats::kPhaseCount> phases_{};
    std::vector<Window> windows_;
    uint64_t windows_dropped_ = 0;
    FrameSample prev_;
    bool have_prev_ = false;
    uint64_t thread_switches_ = 0;
};

}  // namespace playgta6::gpu
