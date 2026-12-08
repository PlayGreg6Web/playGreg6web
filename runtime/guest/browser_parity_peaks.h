#pragma once

// Running peaks of the browser-parity ceilings (#2419, #663). Reporting only: reads the same
// `BrowserParityLiveSample` the guard checks (guest/browser_parity_limit.h) and never decides a
// stop. The peaks show the margin of the runs that stayed under a ceiling and, via
// `first_over_ms`, when a run first crossed it (native runs continue past a crossing unless
// `--browser-profile` is on, #2633).
//
// Pure logic (no platform calls), unit-tested in tests/test_browser_parity_limit.cpp.

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>

#include "guest/browser_parity_limit.h"

namespace playgta6::guest {

// Sampling cadence of the guard's monitor thread (guest/boot.cpp BrowserParityMonitor).
constexpr uint64_t kBrowserParitySampleIntervalMs = 1000;

struct BrowserParityPeak {
    const char* metric;  // same names as BrowserParityBreach::metric
    uint64_t limit;
    uint64_t value = 0;  // running peak; 0 = never seen (or telemetry unavailable)
    uint64_t at_ms = 0;  // boot elapsed ms of the first sample that reached the peak
    std::string phase;   // boot phase (last milestone) at that sample
    bool over = false;          // a sample read above `limit`
    uint64_t first_over_ms = 0;  // boot elapsed ms of the first such sample
};

struct BrowserParityPeaks {
    uint64_t samples = 0;
    BrowserParityPeak metrics[4] = {
        {"thread_count", BrowserParityLimits::kMaxThreads},
        {"host_private_bytes", BrowserParityLimits::kMaxHostPrivateBytes},
        {"gpu_local_bytes", BrowserParityLimits::kMaxGpuLocalBytes},
        {"dstorage_busy_ms", BrowserParityLimits::kMaxDStorageBusyMs},
    };
};

// Folds one live sample into the running peaks. A tie keeps the earlier time/phase.
inline void observe_browser_parity_peaks(BrowserParityPeaks& peaks, const BrowserParityLiveSample& sample,
                                         uint64_t at_ms, std::string_view phase) {
    ++peaks.samples;
    const uint64_t values[4] = {sample.thread_count, sample.host_private_bytes, sample.gpu_local_bytes,
                                sample.dstorage_busy_ms};
    for (size_t i = 0; i < 4; ++i) {
        BrowserParityPeak& peak = peaks.metrics[i];
        if (values[i] > peak.limit && !peak.over) {
            peak.over = true;
            peak.first_over_ms = at_ms;
        }
        if (values[i] > peak.value) {
            peak.value = values[i];
            peak.at_ms = at_ms;
            peak.phase.assign(phase.data(), phase.size());
        }
    }
}

inline double browser_parity_percent(uint64_t value, uint64_t limit) noexcept {
    return limit == 0 ? 0.0 : static_cast<double>(value) * 100.0 / static_cast<double>(limit);
}

namespace detail {

inline std::string browser_parity_json_string(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buf;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

}  // namespace detail

// `{"sample_interval_ms": 1000, "samples": N, "<metric>": {"peak": V, "limit": L, "percent": P,
// "at_ms": T, "phase": "...", "first_over_ms": T}, ...}`; `null` when no sample was taken (run shorter
// than one interval). `at_ms`/`phase` are null for a metric that never read above 0, `first_over_ms`
// for one that never read above its limit.
inline std::string browser_parity_peaks_json(const BrowserParityPeaks& peaks) {
    if (peaks.samples == 0) {
        return "null";
    }
    std::string o = "{\"sample_interval_ms\": " + std::to_string(kBrowserParitySampleIntervalMs) +
                    ", \"samples\": " + std::to_string(peaks.samples);
    for (const BrowserParityPeak& peak : peaks.metrics) {
        char percent[32];
        std::snprintf(percent, sizeof(percent), "%.1f", browser_parity_percent(peak.value, peak.limit));
        o += std::string(", \"") + peak.metric + "\": {\"peak\": " + std::to_string(peak.value) +
             ", \"limit\": " + std::to_string(peak.limit) + ", \"percent\": " + percent;
        if (peak.value == 0) {
            o += ", \"at_ms\": null, \"phase\": null";
        } else {
            o += ", \"at_ms\": " + std::to_string(peak.at_ms) +
                 ", \"phase\": " + detail::browser_parity_json_string(peak.phase);
        }
        o += ", \"first_over_ms\": " + (peak.over ? std::to_string(peak.first_over_ms) : std::string("null")) + "}";
    }
    return o + "}";
}

// Shared between the monitor thread (writer) and the report/fault-record writers (readers).
class BrowserParityPeakTracker {
public:
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        peaks_ = BrowserParityPeaks{};
    }
    void observe(const BrowserParityLiveSample& sample, uint64_t at_ms, std::string_view phase) {
        std::lock_guard<std::mutex> lock(mutex_);
        observe_browser_parity_peaks(peaks_, sample, at_ms, phase);
    }
    BrowserParityPeaks snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return peaks_;
    }
    std::string json() const { return browser_parity_peaks_json(snapshot()); }

private:
    mutable std::mutex mutex_;
    BrowserParityPeaks peaks_;
};

}  // namespace playgta6::guest
