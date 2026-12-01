// Native executor: the adapter a device-loss recovery may come back on. A D3D12 device is one per
// adapter and process; while anything still holds the lost one, a new instance cannot open the adapter
// again (Dawn logs "D3D12CreateDevice failed with DXGI_ERROR_DEVICE_HUNG" while it initializes it) and
// RequestAdapter hands out the next one, on a one-GPU machine the CPU adapter (WARP). Every std-pack
// --live-executor boot that recovered from a TDR did that (device 5 ms instead of ~270 ms, 515 MB of GPU
// memory in use afterwards, d3d10warp.dll on a later crash stack): the frames after it ran in software,
// the GPU stall watch saw nothing complete for 8-20 s (no TDR on a CPU), the executor sat in one batch
// for 26-45 s and the title's 30 s main-loop watchdog fired (host_access_violation@0x1423cf620).
// Holders found: queued shader-worker jobs (each captures the device) and the min-size twin / attachment
// proxy caches, now released by the recovery. A recovery also accepts only the adapter the run started
// on; any other is a failed attempt, retried after a backoff on a new instance. Pure logic, no GPU.
//
// #2707: in 4/4 DEVICE_HUNG losses every one of the 6 attempts was offered only WARP ("D3D12CreateDevice failed
// with DXGI_ERROR_DEVICE_HUNG while initializing adapter"), so every TDR ended the run. A recovery now looks at
// the instance's whole adapter list (not the one RequestAdapter ranks first), takes the entry that is the run's
// GPU (same LUID first), logs the list it was offered each attempt, and keeps asking for longer (the driver's
// reset after a TDR takes seconds) within the title's 30 s main-loop watchdog.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace playgta6::gpu::native_exec {

struct AdapterIdentity {
    std::string backend;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    bool cpu = false;
    std::string description;  // for the log only
    uint64_t luid = 0;        // the D3D adapter LUID (high << 32 | low); 0: unknown. A tiebreak between identical GPUs.
};

inline bool same_adapter(const AdapterIdentity& first, const AdapterIdentity& now) {
    return now.backend == first.backend && now.cpu == first.cpu && now.vendor_id == first.vendor_id &&
           now.device_id == first.device_id;
}

// The adapter a recovery takes out of what the new instance offers: the run's own GPU (same backend, vendor,
// device, never a CPU adapter in its place), the one with the run's LUID when two identical GPUs are offered.
// -1: it is not offered (yet).
inline int pick_recovery_adapter(const AdapterIdentity& run, const std::vector<AdapterIdentity>& offered) {
    int first = -1;
    for (size_t i = 0; i < offered.size(); ++i) {
        if (!same_adapter(run, offered[i])) continue;
        if (run.luid != 0 && offered[i].luid == run.luid) return static_cast<int>(i);
        if (first < 0) first = static_cast<int>(i);
    }
    return first;
}

// "name (CPU) | name": the list a recovery attempt was offered, for its log line and error.
inline std::string describe_offered_adapters(const std::vector<AdapterIdentity>& offered) {
    if (offered.empty()) return "no adapter";
    std::string out;
    for (const AdapterIdentity& a : offered) {
        if (!out.empty()) out += " | ";
        out += a.description.empty() ? a.backend : a.description;
        if (a.cpu) out += " (CPU)";
    }
    return out;
}

// Device-loss recovery attempts and the pause before each (attempt 0 starts at once). The driver resets the
// adapter after a TDR over seconds; the schedule stays well inside the title's 30 s main-loop watchdog (the
// first release alone takes ~4 s on a big device): 0.25 + 0.5 + 1 + 2 + 4 + 6 = 13.75 s of waiting.
constexpr int kRecoveryAttempts = 7;
inline uint32_t recovery_backoff_ms(int attempt) {
    if (attempt <= 0) return 0;
    const uint32_t ms = 250u << (attempt - 1 > 5 ? 5 : attempt - 1);
    return ms > 6000u ? 6000u : ms;
}

}  // namespace playgta6::gpu::native_exec
