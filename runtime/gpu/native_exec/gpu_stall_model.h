// Native executor: GPU stall watch. The in-world scene of the std-pack --live-executor boots ended with
// the title's own crash (sub_1423CF620, called by its hang watchdog sub_142215A60 after 30 s without a
// main-loop heartbeat) at ~170 s, ~293 s, ~399 s, ~542 s and ~612 s. Every time the live executor was inside
// one batch for 25-40 s: Dawn's Queue::Submit waited in WaitForSerial for a free command allocator (all in
// flight) while the GPU completed nothing, without a TDR. The pump queue filled, the guest thread that submits
// the next batch blocked in LivePump::submit holding the device lock, ExecuteCommandLists, the render thread
// and the main loop waited behind it. The oldest unfinished submit of every such stall (and of the TDRs
// before them) was the compute pass 0x56d744a4394aeb41 with its one indirect dispatch (cs 0x694fe11e60e62233).
//
// The executor signals a fence of its own after every tracked submit; a watcher thread reads the fence's
// completed value. When work is pending and the completed value has not moved for `threshold_ns`, the GPU
// is stalled: the stall is logged and counted (gpu_stall_events) and the configured action runs
// (GpuStallAction): Stop (the default) ends the run with the fault kind "gpu_stall" and a record of the
// oldest unfinished submit instead of blocking until the title's own watchdog crashes it; Recover removes
// the D3D12 device (ID3D12Device5::RemoveDevice) so Dawn's waits return and the device-loss recovery
// continues the run; Report only logs and counts. A single submit is kept under Windows' ~2 s TDR by the
// submit budget, so a GPU that completes nothing for several seconds is not busy with a long submit.
// Pure logic, no GPU.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace playgta6::gpu::native_exec {

// Below the title's ~30 s main-loop watchdog (sub_142215A60), which crashes the title after that long.
constexpr uint64_t kDefaultGpuStallNs = 10000ull * 1000000ull;

// What the watcher does once a stall fires. Default: not chosen by the options (the environment decides:
// PG6_GPU_STALL_REMOVE=1 is Recover, otherwise Stop).
enum class GpuStallAction : uint8_t { Default, Report, Stop, Recover };

inline const char* gpu_stall_action_name(GpuStallAction a) {
    switch (a) {
        case GpuStallAction::Report: return "report";
        case GpuStallAction::Stop: return "stop";
        case GpuStallAction::Recover: return "recover";
        default: return "default";
    }
}

// "report" / "stop" / "recover" (--gpu-stall-action); anything else is Default.
inline GpuStallAction parse_gpu_stall_action(const char* s) {
    if (!s) return GpuStallAction::Default;
    if (!std::strcmp(s, "report")) return GpuStallAction::Report;
    if (!std::strcmp(s, "stop")) return GpuStallAction::Stop;
    if (!std::strcmp(s, "recover")) return GpuStallAction::Recover;
    return GpuStallAction::Default;
}

// The action in force: the option when it chose one, else PG6_GPU_STALL_REMOVE=1 (the earlier opt-in
// switch) is Recover, else Stop.
inline GpuStallAction resolve_gpu_stall_action(GpuStallAction option, const char* env_remove) {
    if (option != GpuStallAction::Default) return option;
    return env_remove && env_remove[0] == '1' ? GpuStallAction::Recover : GpuStallAction::Stop;
}

// PG6_GPU_STALL_MS: milliseconds without GPU progress before a stall is reported; "0" = off. Anything
// else that is not a number keeps the default.
inline uint64_t gpu_stall_threshold_ns(const char* env) {
    if (!env || !*env || env[0] == '-') return kDefaultGpuStallNs;
    char* end = nullptr;
    const unsigned long long ms = std::strtoull(env, &end, 10);
    if (end == env || *end != '\0') return kDefaultGpuStallNs;
    return ms > UINT64_MAX / 1000000ull ? UINT64_MAX : ms * 1000000ull;
}

class GpuStallWatch {
public:
    explicit GpuStallWatch(uint64_t threshold_ns = kDefaultGpuStallNs) : threshold_ns_(threshold_ns) {}

    // A new device (or none): forget the old fence's values.
    void reset() {
        pending_since_ = 0;
        last_completed_ = 0;
        fired_ = false;
    }

    // One watcher sample: the last value signaled after a submit, the fence's completed value, the time.
    // True once per stall (until the GPU makes progress again or reset()).
    bool sample(uint64_t signaled, uint64_t completed, uint64_t now_ns) {
        if (threshold_ns_ == 0) return false;
        if (completed >= signaled) {  // idle (a removed device reports UINT64_MAX)
            pending_since_ = 0;
            last_completed_ = completed;
            fired_ = false;
            return false;
        }
        if (pending_since_ == 0 || completed != last_completed_) {  // work pending, or the GPU progressed
            pending_since_ = now_ns;
            last_completed_ = completed;
            fired_ = false;
            return false;
        }
        if (fired_ || now_ns - pending_since_ < threshold_ns_) return false;
        fired_ = true;
        return true;
    }

    // How long the GPU has completed nothing while work is pending (0 when idle or progressing).
    uint64_t stalled_ns(uint64_t now_ns) const { return pending_since_ ? now_ns - pending_since_ : 0; }
    uint64_t threshold_ns() const { return threshold_ns_; }

private:
    uint64_t threshold_ns_;
    uint64_t pending_since_ = 0;
    uint64_t last_completed_ = 0;
    bool fired_ = false;
};

// The stall record (JSON object) for the boot report: why the run stopped (or recovered), how long the GPU
// completed nothing, and what the oldest unfinished submit held. `oldest_submit_json` and `guest_json` are
// JSON values ("null" when unknown); the first is the in-flight record's entry for the oldest incomplete
// submit (seq, frame, draws / dispatches / indirect, the pipelines it holds), the second the guest-side
// counters (null bindings, HandleOutOfRange).
inline std::string gpu_stall_record_json(GpuStallAction action, uint64_t stalled_ns, uint64_t threshold_ns,
                                         uint64_t completed, uint64_t signaled, uint64_t inflight_submits,
                                         const std::string& oldest_submit_json, const std::string& guest_json) {
    return "{\"kind\": \"gpu_stall\", \"action\": \"" + std::string(gpu_stall_action_name(action)) +
           "\", \"stalled_ms\": " + std::to_string(stalled_ns / 1000000ull) +
           ", \"threshold_ms\": " + std::to_string(threshold_ns / 1000000ull) +
           ", \"fence_completed\": " + std::to_string(completed) + ", \"fence_signaled\": " + std::to_string(signaled) +
           ", \"inflight_submits\": " + std::to_string(inflight_submits) +
           ", \"oldest_submit\": " + (oldest_submit_json.empty() ? std::string("null") : oldest_submit_json) +
           ", \"guest\": " + (guest_json.empty() ? std::string("null") : guest_json) + "}";
}

// The watcher's decision logic over one fence, with counters; the executor feeds it the real fence, the unit
// tests a fake one that never advances. step() is one sample.
class GpuStallMonitor {
public:
    struct Step {
        bool fired = false;                       // a new stall: run `action`
        GpuStallAction action = GpuStallAction::Report;
        uint64_t stalled_ns = 0;
    };

    GpuStallMonitor(uint64_t threshold_ns, GpuStallAction action) : watch_(threshold_ns), action_(action) {}

    Step step(uint64_t signaled, uint64_t completed, uint64_t now_ns) {
        Step s;
        s.fired = watch_.sample(signaled, completed, now_ns);
        s.stalled_ns = watch_.stalled_ns(now_ns);
        if (s.stalled_ns > max_stalled_ns_) max_stalled_ns_ = s.stalled_ns;
        if (!s.fired) return s;
        s.action = action_;
        ++events_;
        if (action_ == GpuStallAction::Stop) ++stops_;
        if (action_ == GpuStallAction::Recover) ++recoveries_;
        return s;
    }
    void reset() { watch_.reset(); }

    GpuStallAction action() const { return action_; }
    uint64_t threshold_ns() const { return watch_.threshold_ns(); }
    uint64_t events() const { return events_; }
    uint64_t stops() const { return stops_; }
    uint64_t recoveries() const { return recoveries_; }
    uint64_t max_stalled_ns() const { return max_stalled_ns_; }

private:
    GpuStallWatch watch_;
    GpuStallAction action_;
    uint64_t events_ = 0, stops_ = 0, recoveries_ = 0, max_stalled_ns_ = 0;
};

}  // namespace playgta6::gpu::native_exec
