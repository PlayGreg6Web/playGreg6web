#pragma once

// Opt-in bind-group id lifecycle trace, runtime side (#2419; boot option "bind_group_trace").
//
// Every id the bridge retires (defer_destroy_resource / destroy_or_defer_resource) is remembered with
// the reason in effect on that thread (ReasonScope; budget pass, end-of-epoch eviction, resource
// invalidation, ...) until a CreateBindGroup2 for the id is seen again. At ExecuteCommandLists each
// list's prelude and stream are walked: a SetBindGroup2 naming a retired id is counted by reason and by
// whether the list runs for the first time since its Reset or again (a re-executed closed list). The
// worker's `?bgTrace=1` (web/workers/bind_group_lifecycle_trace.js) classifies the same ids on its side.
//
// Off: enabled() is one relaxed load and nothing else runs.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace playgta6::gpu::bind_group_trace {

enum class Reason : uint8_t {
    Other = 0,
    BudgetPass,       // StateBridgeDevice::enforce_bind_group_budget_pass
    BudgetDrained,    // a queued budget eviction / invalidation drained by the owning list
    EpochEvict,       // CommandListBridge::Reset: per-list cache end_epoch
    RefreshOwned,     // CommandListBridge::Reset: groups the execute-time refresh created
    Present,          // CommandListBridge::Present
    Invalidate,       // StateBridgeDevice::unregister_resources: groups binding a released resource
    TextureReplaced,  // StateBridgeDevice::register_texture with a new description
    ListDestroyed,    // ~CommandListBridge
    SharedDuplicate,  // create_or_acquire_shared_bind_group lost the publish race
    BindRebuild,      // CommandListBridge::apply_bind_groups: a cached group rebuilt or replaced while recording
    Count,
};

const char* reason_name(Reason r) noexcept;

using LogFn = std::function<void(const std::string&)>;

namespace detail {
extern std::atomic<bool> g_enabled;
}

inline bool enabled() noexcept { return detail::g_enabled.load(std::memory_order_relaxed); }

// `log` gets the `[bg_trace_rt]` lines (first hits, periodic summary). Clears previous state.
void enable(LogFn log, uint32_t summary_every_executes = 2000);
void disable();

// The reason the current thread's retirements are tagged with while the scope lives (innermost wins).
class ReasonScope {
public:
    explicit ReasonScope(Reason r) noexcept;
    ~ReasonScope();
    ReasonScope(const ReasonScope&) = delete;
    ReasonScope& operator=(const ReasonScope&) = delete;

private:
    Reason prev_;
    bool active_;
};

// The bridge decided to destroy `id` (any resource id; only bind-group ids are ever looked up).
// The first reason sticks until a CreateBindGroup2 for the id is seen.
void note_retire(uint32_t id);
// The DestroyResource for `id` was written to an encoder (immediately or by a deferred flush): a later
// set of the id is an unknown bind group on the worker, not just a group retired but still alive.
void note_destroy_emitted(uint32_t id);

// One executed command list: its prelude (deferred copies, execute-time bind group refresh) and its
// recorded stream. `executions` = times the list has executed since its Reset, this one included.
void check_execute(std::span<const uint8_t> prelude, std::span<const uint8_t> list, uint32_t executions);

// A packet stream written to the worker (Device::write_sink_locked). Remembers the layout ids created
// (CreateBindGroupLayout / CreatePipelineLayout) and destroyed, and checks every layout reference
// (CreatePipelineLayout and CreateBindGroup2 -> bind group layout, CreateRenderPipeline2 /
// CreateComputePipeline2 -> pipeline layout) against them: a reference to a layout never written is
// counted as destroyed, held (`held(id)`: its create is still parked as a deferred device object) or
// never sent, and the first ones are logged as `[bg_trace_rt] {"unsent_layout": ...}` lines.
// Also checks every SetBindGroup2 against the ids whose DestroyResource the sink already wrote (in
// the order the worker reads them, whatever encoder wrote them): a hit is an "unknown bind group" on
// the worker, counted by the destroy's retire reason or as untraced (no note_retire named the id), and
// the first ones are logged as `[bg_trace_rt] {"stale_set": ...}` lines.
void note_sink(std::span<const uint8_t> bytes, const std::function<bool(uint32_t)>& held);

struct Stats {
    uint64_t retired = 0;
    uint64_t executes = 0;
    uint64_t reexecutes = 0;           // lists executed again without a Reset
    uint64_t sets_checked = 0;
    uint64_t retired_sets = 0;         // SetBindGroup2 of a retired id
    uint64_t retired_sets_reexec = 0;  // ... in a re-executed list
    uint64_t emitted_sets = 0;         // ... whose DestroyResource was already written
    uint64_t emitted_sets_by_reason[static_cast<size_t>(Reason::Count)] = {};
    uint64_t retired_sets_by_reason[static_cast<size_t>(Reason::Count)] = {};
    uint64_t retired_sets_reexec_by_reason[static_cast<size_t>(Reason::Count)] = {};
    uint64_t tracked_ids = 0;
    uint64_t layouts_sent = 0;  // CreateBindGroupLayout + CreatePipelineLayout written
    uint64_t layout_refs_checked = 0;
    uint64_t unsent_layout_refs = 0;            // references to a layout not written (or destroyed) before
    uint64_t unsent_layout_refs_held = 0;       // ... whose create is still parked
    uint64_t unsent_layout_refs_destroyed = 0;  // ... whose DestroyResource was written
    uint64_t sink_sets_checked = 0;             // SetBindGroup2 written to the sink
    uint64_t sink_stale_sets = 0;               // ... naming an id whose DestroyResource was written before
    uint64_t sink_stale_sets_untraced = 0;      // ... destroyed outside note_retire
    uint64_t sink_stale_sets_by_reason[static_cast<size_t>(Reason::Count)] = {};
};
Stats stats();
std::string summary_json();

}  // namespace playgta6::gpu::bind_group_trace
