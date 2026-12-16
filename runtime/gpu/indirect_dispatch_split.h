// Oversize indirect dispatches (#2419, #3119): a GPU-written dispatch record may ask for more than
// WebGPU's maxComputeWorkgroupsPerDimension (65,535) workgroups in one dimension, which console
// hardware runs and WebGPU does not. The ExecuteIndirect clamp pass (state_bridge indirect_clamp_wgsl,
// kind 2) cuts such a record to 65,535 per dimension (and 2^18 groups in all), so the rest of the work
// is dropped. This module counts those records on the GPU (no stall: an async readback of four
// counters, at most one in flight) for the boot report, and, behind PG6_INDIRECT_SPLIT=1, turns each
// dispatch command into `slots` chained dispatches read from 256-byte slots of the clamp ring:
//
//   slot k (k < slots), words: [0..2] x_k, y, z (the DispatchIndirect args; x_k = 0 past the end)
//                              [4..6] base: k * 65535, 0, 0 (the slot's first workgroup id)
//                              [8..10] the whole (clamped) grid x, y, z
//
// Slots are 256-byte aligned, so a consumer can bind its slot as a read-only storage buffer with a
// dynamic offset. The translator has no such binding yet: its compute stages seed TGID from
// @builtin(workgroup_id) alone, so with the flag on, slots k >= 1 see workgroup ids from 0 again.
// The flag is for bring-up and measurement until the translator reads `base` (and `grid` in place
// of num_workgroups); see docs/gpu_commands.md "Oversize indirect dispatches".
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace playgta6::gpu::indirect_split {

inline constexpr uint32_t kMaxDim = 65535;                 // WebGPU default maxComputeWorkgroupsPerDimension
inline constexpr uint32_t kSlotBytes = 256;                 // minStorageBufferOffsetAlignment
inline constexpr uint32_t kSlotWords = kSlotBytes / 4u;
inline constexpr uint32_t kMaxSlots = 32;                   // 32 x 65535 = 2,097,120 groups along x
inline constexpr uint32_t kMaxSplitGroups = 1u << 22;       // x * y * z cap (a direct dispatch's TDR guard)
inline constexpr uint32_t kMaxBogusDim = 1u << 24;          // > 16M groups in one dim = garbage/corrupt indirect args
inline constexpr uint32_t kWindowBytes = kMaxSlots * kSlotBytes;  // one command at kMaxSlots
// Clamp shader kind of a split dispatch; params[6] (index_limit) carries the slots per command.
inline constexpr uint32_t kClampKind = 5;
// GPU counters (binding 4 of the clamp pass, atomic words):
//   0: dispatch commands with a dimension over kMaxDim
//   1: the largest x of those
//   2: dispatch commands whose emitted grid covers less than the record (work dropped)
//   3: dispatch commands split into more than one slot
//   4..35: up to kMaxTrackedShaders pairs of (shader_tag, max_x) for offending shaders
inline constexpr uint32_t kMaxTrackedShaders = 16;
inline constexpr uint32_t kStatsWords = 4 + 2 * kMaxTrackedShaders;
inline constexpr uint32_t kStatsBufferBytes = 256;
static_assert(kStatsWords * 4u <= kStatsBufferBytes);

// Assigns/returns a stable 1-based 24-bit tag for `shader_hash` (0 when hash == 0) and packs
// `(tag << 8) | (split_slots & 0xFF)` into the dispatch clamp's `index_limit` word.
uint32_t register_shader(uint64_t shader_hash);
uint32_t pack_dispatch_index_limit(uint64_t shader_hash, uint32_t split_slots);
// True once an async stats readback has observed `shader_hash` emitting an oversize dispatch.
bool shader_seen_oversize(uint64_t shader_hash);
// Highest observed x dimension for `shader_hash` (0 if never seen oversize).
uint32_t shader_observed_max_x(uint64_t shader_hash);
// Immediately records a valid oversize x dimension (kMaxDim < max_x <= kMaxBogusDim) observed on
// CPU-visible indirect arguments so the very first dispatch splits with 0 dropped workgroups.
void note_observed_oversize(uint64_t shader_hash, uint32_t max_x);
// Diagnostic counter readback cadence (dispatch executions between readbacks). A readback ends the
// open compute pass and breaks dispatch_clamp_batch_, so steady state stays at 4096 while adaptive
// discovery (when new compute shaders appear or drops increase) samples every 64 dispatches (#2419, #3380).
inline constexpr uint32_t kDefaultReadbackInterval = 4096;
inline constexpr uint32_t kDiscoveryReadbackInterval = 64;

// Oversize indirect dispatch splitting: enabled by default in selective per-shader mode (splits
// shaders observed with valid kMaxDim < max_x <= kMaxBogusDim; PG6_INDIRECT_SPLIT=0 disables,
// PG6_INDIRECT_SPLIT=all splits every indirect dispatch; tests override).
bool enabled();
bool force_all();
void set_enabled_for_testing(int value);  // -1: back to default/environment, 0: off, 1: force all

// Selects the split slot count for `shader_hash`: 0 when disabled, when `shader_hash` has not been
// observed oversize (unless force_all), or when its observed max_x exceeds kMaxBogusDim.
uint32_t slots_for_shader(uint64_t shader_hash, uint32_t count, uint32_t window_bytes);

// Slots per command for an execution of `count` dispatch commands within a `window_bytes` output
// window: 0 when the execution cannot split (count 0, or fewer than two slots per command fit).
constexpr uint32_t slots_for(uint32_t count, uint32_t window_bytes) {
    if (count == 0) return 0;
    const uint32_t fit = window_bytes / kSlotBytes / count;
    const uint32_t slots = fit < kMaxSlots ? fit : kMaxSlots;
    return slots >= 2 ? slots : 0;
}

// CPU model of the split shader (tests): one slot's words for record (x, y, z).
struct Slot {
    uint32_t x = 0, y = 0, z = 0;  // dispatch args
    uint32_t base_x = 0;
    uint32_t grid_x = 0, grid_y = 0, grid_z = 0;
};
struct Plan {
    uint32_t grid_x = 0, grid_y = 0, grid_z = 0;  // what the slots cover in all
    bool oversize = false;                        // a dimension over kMaxDim
    bool dropped = false;                         // grid smaller than the record
    bool split = false;                           // more than one non-empty slot
};
Plan plan(uint32_t x, uint32_t y, uint32_t z, uint32_t slots, Slot* out /* [slots] */);

// Host side of the counters: the readback target and its bookkeeping (one in flight at a time).
class OversizeReadback {
public:
    explicit OversizeReadback(uint32_t interval = kDefaultReadbackInterval, bool adaptive = false)
        : words_(std::make_unique<uint32_t[]>(kStatsWords)),
          interval_(interval > 0 ? interval : 1u),
          adaptive_(adaptive) {}
    // Publishes a landed readback; true when a new one may be issued (none in flight, rate limit met).
    bool poll_and_ready();
    // Fills the readback target for a new readback; returns the sequence number.
    uint32_t issue(uint64_t* dst_addr, uint64_t* done_addr);
    uint32_t interval() const noexcept { return interval_; }
    void set_interval(uint32_t interval) noexcept { interval_ = interval > 0 ? interval : 1u; }
    bool adaptive() const noexcept { return adaptive_; }
    void set_adaptive(bool adaptive) noexcept { adaptive_ = adaptive; }
    void reset_for_testing() noexcept;

private:
    std::unique_ptr<uint32_t[]> words_;
    std::atomic<uint32_t> done_{0};
    uint32_t issued_ = 0;
    uint32_t consumed_ = 0;
    uint32_t since_ = 0;
    uint32_t interval_ = kDefaultReadbackInterval;
    bool adaptive_ = false;
    bool discovery_active_ = false;
    uint64_t issued_discovery_epoch_ = 0;
    uint64_t settled_discovery_epoch_ = 0;
    uint32_t last_oversize_seen_ = 0;
    uint32_t last_dropped_seen_ = 0;
};
// The process's readback state (the bridge thread polls and issues it).
OversizeReadback& readback();

// Latest published counters (cumulative since boot) plus host counts, for the boot report:
// {"oversize_commands":N,"max_x":N,"dropped_commands":N,"split_commands":N,"readbacks":N,
//  "split_enabled":B,"split_executions":N,"split_dispatches":N}
std::string report_json();
void note_split_execution(uint32_t dispatches);
void reset_for_testing();

}  // namespace playgta6::gpu::indirect_split
