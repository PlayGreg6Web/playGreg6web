#pragma once

// Live Chrome Wasm64 browser-parity ceilings for native `playgta6_boot` runs (#2419, #663, #2633).
// Every native run samples them and reports a crossing (log line + boot report). Only with
// `--browser-profile` (or PG6_BROWSER_PROFILE=1) does a crossing hard-stop the boot, so native runs
// can reach and inspect phases (the 3D world) that the browser cannot reach yet.
//
// Pure logic header (no platform calls, no exceptions, no regex) so all limit checks, telemetry
// guards, and message formatting are unit-tested deterministically.

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#include "os/host_memory_attribution.h"

namespace playgta6::guest {

// Fixed Chrome Wasm64 ceilings.
struct BrowserParityLimits {
    // Chrome em-pthread Web Worker isolate / ArrayBuffer wall (browser crashes at 67 pthreads).
    static constexpr uint64_t kMaxThreads = 64ULL;
    // Private host RAM ceiling (12 GiB).
    static constexpr uint64_t kMaxHostPrivateBytes = uint64_t{12} << 30;
    // GPU local dedicated VRAM ceiling (3 GiB).
    static constexpr uint64_t kMaxGpuLocalBytes = uint64_t{3} << 30;
    // DirectStorage worker stall ceiling (30 s, matching sub_142215A60 hang watchdog).
    static constexpr uint64_t kMaxDStorageBusyMs = 30000ULL;
};

struct BrowserParityLiveSample {
    uint64_t thread_count = 0;
    uint64_t host_private_bytes = 0;
    uint64_t gpu_local_bytes = 0;
    uint64_t dstorage_busy_ms = 0;
};

struct BrowserParityBreach {
    bool exceeded = false;
    const char* metric = "";
    uint64_t value = 0;
    uint64_t limit = 0;
    std::string message;
};

// Parses `"worker busy <N> ms"` from `os::scarlett::guest_api::dstorage_debug_state()`.
// Returns 0 when idle, missing, malformed, or negative. Exception-free and regex-free.
inline uint64_t parse_dstorage_busy_ms(std::string_view debug_state) noexcept {
    constexpr std::string_view kPrefix = "worker busy ";
    const size_t pos = debug_state.find(kPrefix);
    if (pos == std::string_view::npos) {
        return 0;
    }
    size_t i = pos + kPrefix.size();
    if (i >= debug_state.size() || debug_state[i] < '0' || debug_state[i] > '9') {
        return 0;
    }
    constexpr uint64_t kMax = ~uint64_t{0};
    uint64_t value = 0;
    while (i < debug_state.size() && debug_state[i] >= '0' && debug_state[i] <= '9') {
        const uint64_t digit = static_cast<uint64_t>(debug_state[i] - '0');
        if (value > (kMax - digit) / 10ULL) {
            value = kMax;
        } else {
            value = value * 10ULL + digit;
        }
        ++i;
    }
    constexpr std::string_view kSuffix = " ms";
    if (debug_state.substr(i, kSuffix.size()) != kSuffix) {
        return 0;
    }
    const size_t after = i + kSuffix.size();
    if (after < debug_state.size()) {
        const char next = debug_state[after];
        if ((next >= 'a' && next <= 'z') || (next >= 'A' && next <= 'Z') || (next >= '0' && next <= '9')) {
            return 0;
        }
    }
    return value;
}

// Projects a platform `HostMemorySample` and DirectStorage debug state into a live parity sample.
// When `exact_wasm_threads != 0` (computed from lock-free guest + `ScopedRuntimeWasmThread`
// counters in `os/runtime_thread_counter.h`), it is used directly as `sample.thread_count` so
// Dawn's statically-linked GPU-process `WorkerTaskPool` threads never false-trigger the 64-thread
// Chrome Wasm64 guardrail. Otherwise falls back to `os::effective_wasm_equivalent_threads(mem.stacks)`
// (preserving 100% backward compatibility for 2-argument callers), zeroing any unavailable platform
// telemetry (`stacks.valid == false`, `have_gpu == false`) so unsupported host queries never false-trigger.
inline BrowserParityLiveSample make_browser_parity_sample(const os::HostMemorySample& mem,
                                                          std::string_view dstorage_debug_state,
                                                          uint64_t exact_wasm_threads = 0) noexcept {
    BrowserParityLiveSample sample;
    sample.thread_count = exact_wasm_threads != 0ULL
                              ? exact_wasm_threads
                              : static_cast<uint64_t>(os::effective_wasm_equivalent_threads(mem.stacks));
    sample.host_private_bytes = mem.private_bytes;
    sample.gpu_local_bytes = mem.have_gpu ? mem.gpu_local_usage : 0ULL;
    sample.dstorage_busy_ms = parse_dstorage_busy_ms(dstorage_debug_state);
    return sample;
}

namespace detail {

inline std::string format_browser_parity_count(uint64_t count) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%" PRIu64, count);
    return std::string(buf);
}

inline std::string format_browser_parity_gib(uint64_t bytes) {
    char buf[48];
    const double gib = static_cast<double>(bytes) / static_cast<double>(uint64_t{1} << 30);
    std::snprintf(buf, sizeof(buf), "%.2f GiB", gib);
    return std::string(buf);
}

inline std::string format_browser_parity_ms(uint64_t ms) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%" PRIu64 " ms", ms);
    return std::string(buf);
}

inline BrowserParityBreach make_browser_parity_breach(const char* metric,
                                                      uint64_t value,
                                                      uint64_t limit,
                                                      const std::string& formatted_value,
                                                      const std::string& formatted_limit,
                                                      bool hard_stop) {
    BrowserParityBreach breach;
    breach.exceeded = true;
    breach.metric = metric;
    breach.value = value;
    breach.limit = limit;
    const std::string what = std::string(metric) + " (" + formatted_value + ") exceeded Chrome Wasm64 limit (" +
                             formatted_limit + ").";
    breach.message = hard_stop ? "[browser-parity] HARD STOP: " + what +
                                     " Fix this browser limit first before continuing native-only work "
                                     "(--browser-profile; see #2419)."
                               : "[browser-parity] over limit (report only): " + what +
                                     " The native boot continues; --browser-profile makes this a hard stop (see #2633).";
    return breach;
}

}  // namespace detail

// Evaluates a live sample against fixed Chrome Wasm64 ceilings in deterministic order:
//   1. thread_count (> 64)
//   2. host_private_bytes (> 12 GiB)
//   3. gpu_local_bytes (> 3 GiB)
//   4. dstorage_busy_ms (> 30000 ms)
// Zero values (missing/unavailable telemetry) never breach. `hard_stop` only picks the message
// wording (the caller decides whether a breach stops the boot).
inline BrowserParityBreach check_browser_parity_limits(const BrowserParityLiveSample& sample, bool hard_stop = true) {
    if (sample.thread_count > BrowserParityLimits::kMaxThreads) {
        return detail::make_browser_parity_breach(
            "thread_count", sample.thread_count, BrowserParityLimits::kMaxThreads,
            detail::format_browser_parity_count(sample.thread_count),
            detail::format_browser_parity_count(BrowserParityLimits::kMaxThreads), hard_stop);
    }
    if (sample.host_private_bytes > BrowserParityLimits::kMaxHostPrivateBytes) {
        return detail::make_browser_parity_breach(
            "host_private_bytes", sample.host_private_bytes, BrowserParityLimits::kMaxHostPrivateBytes,
            detail::format_browser_parity_gib(sample.host_private_bytes),
            detail::format_browser_parity_gib(BrowserParityLimits::kMaxHostPrivateBytes), hard_stop);
    }
    if (sample.gpu_local_bytes > BrowserParityLimits::kMaxGpuLocalBytes) {
        return detail::make_browser_parity_breach(
            "gpu_local_bytes", sample.gpu_local_bytes, BrowserParityLimits::kMaxGpuLocalBytes,
            detail::format_browser_parity_gib(sample.gpu_local_bytes),
            detail::format_browser_parity_gib(BrowserParityLimits::kMaxGpuLocalBytes), hard_stop);
    }
    if (sample.dstorage_busy_ms > BrowserParityLimits::kMaxDStorageBusyMs) {
        return detail::make_browser_parity_breach(
            "dstorage_busy_ms", sample.dstorage_busy_ms, BrowserParityLimits::kMaxDStorageBusyMs,
            detail::format_browser_parity_ms(sample.dstorage_busy_ms),
            detail::format_browser_parity_ms(BrowserParityLimits::kMaxDStorageBusyMs), hard_stop);
    }
    return BrowserParityBreach{};
}

}  // namespace playgta6::guest
