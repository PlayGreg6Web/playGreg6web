// Native executor: how a device-loss recovery replays the journal (pure logic, no GPU).
//
// The journal used to be re-dispatched in creation order, so every pipeline (the prewarm creates
// hundreds ahead of use) went to Dawn's compile queue in the order the title made it, not the order
// it is needed in: the pipelines of the first frames after the recovery sat behind ones the title
// will not draw for minutes, and the frames dropped their draws as pipeline_pending until the queue
// drained. Now the replay has three phases (resources, pipelines, v1 bind groups) and the pipelines
// are queued by recent use: pipelines drawn / dispatched within the last `hot_frames` presents first
// (most recent first), then older ones, then the ones the title never used. A recompile is counted
// apart from a creation the title asked for.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::native_exec {

// Replay phase of a journaled creation packet. Everything a pipeline is built from (shaders, layouts)
// is a resource; a v1 bind group takes its layout from its pipeline, so it follows the pipelines.
// (CreateBindGroup2 is not replayed at all: the stream rebinds it on first use.)
enum class ReplayPhase : uint8_t { Resources = 0, Pipelines = 1, BindGroups = 2 };

inline ReplayPhase replay_phase(uint16_t opcode) {
    switch (static_cast<GpuOpcode>(opcode)) {
        case GpuOpcode::CreateRenderPipeline:
        case GpuOpcode::CreateComputePipeline:
        case GpuOpcode::CreateRenderPipeline2:
        case GpuOpcode::CreateComputePipeline2:
            return ReplayPhase::Pipelines;
        case GpuOpcode::CreateBindGroup:
            return ReplayPhase::BindGroups;
        default:
            return ReplayPhase::Resources;
    }
}

inline bool is_compute_pipeline_opcode(uint16_t opcode) {
    return opcode == static_cast<uint16_t>(GpuOpcode::CreateComputePipeline) ||
           opcode == static_cast<uint16_t>(GpuOpcode::CreateComputePipeline2);
}

// A pipeline's use by the stream. `last_use` is the present index of its last draw / dispatch plus 1
// (0 = never used), `uses` the number of draws / dispatches that went through it.
struct PipeUseRec {
    uint64_t last_use = 0;
    uint64_t uses = 0;
};

struct ReplayPipe {
    uint32_t id = 0;
    bool compute = false;
    PipeUseRec use;
};

enum class PipeTier : uint8_t { Hot = 0, Warm = 1, Unused = 2 };

// Hot: used within the last `hot_frames` presents (inclusive) before the loss.
inline PipeTier pipe_tier(const PipeUseRec& u, uint64_t now_present, uint64_t hot_frames) {
    if (u.last_use == 0) return PipeTier::Unused;
    const uint64_t last = u.last_use - 1;
    const uint64_t age = now_present > last ? now_present - last : 0;
    return age <= hot_frames ? PipeTier::Hot : PipeTier::Warm;
}

struct PipeReplayPlan {
    std::vector<size_t> order;  // indices into the input, in the order the pipelines are created
    size_t hot = 0, warm = 0, unused = 0;
};

// Hot first, then warm, then unused; inside a used tier the most recently used first, then the most
// used. Ties keep the journal order (a stable sort), which also keeps two journal entries of the same
// id (a pipeline created twice under one id) in their original order: they share one use record.
inline PipeReplayPlan plan_pipeline_replay(const std::vector<ReplayPipe>& pipes, uint64_t now_present, uint64_t hot_frames) {
    PipeReplayPlan plan;
    plan.order.resize(pipes.size());
    for (size_t i = 0; i < pipes.size(); ++i) plan.order[i] = i;
    std::stable_sort(plan.order.begin(), plan.order.end(), [&](size_t a, size_t b) {
        const PipeTier ta = pipe_tier(pipes[a].use, now_present, hot_frames);
        const PipeTier tb = pipe_tier(pipes[b].use, now_present, hot_frames);
        if (ta != tb) return ta < tb;
        if (ta == PipeTier::Unused) return false;
        if (pipes[a].use.last_use != pipes[b].use.last_use) return pipes[a].use.last_use > pipes[b].use.last_use;
        return pipes[a].use.uses > pipes[b].use.uses;
    });
    for (const ReplayPipe& p : pipes) {
        switch (pipe_tier(p.use, now_present, hot_frames)) {
            case PipeTier::Hot: ++plan.hot; break;
            case PipeTier::Warm: ++plan.warm; break;
            case PipeTier::Unused: ++plan.unused; break;
        }
    }
    return plan;
}

// How the recovery waits for its hot pipelines. A pipeline whose shader is still on a shader worker is
// only handed to Dawn once it is settled, so waiting for the hot ones one by one (settle, then wait for
// the compile, then the next) built them serially: 1,198 hot pipelines, 329 compiled in the 3 s cap.
// Now every hot pipeline is handed over first (a sweep of the ones whose shaders are ready, then the
// rest in queue order, blocking on a shader only when nothing else is left to start), so Dawn's pool
// compiles them side by side, and only then are they waited for in the same order.
//   issue(i, left_ns)  true once the compile of hot pipeline i runs (or is done); left_ns = 0: no blocking
//   finish(i, left_ns) true once that compile is done; false when left_ns ran out first
//   now_ns()           monotonic clock
// Returns how many pipelines were not finished when `budget_ns` ran out.
template <class Issue, class Finish, class Clock>
size_t wait_hot_pipelines_parallel(size_t count, uint64_t budget_ns, Issue issue, Finish finish, Clock now_ns) {
    const uint64_t t0 = now_ns();
    auto left = [&] {
        const uint64_t spent = now_ns() - t0;
        return spent >= budget_ns ? uint64_t{0} : budget_ns - spent;
    };
    std::vector<uint8_t> issued(count, 0);
    for (size_t i = 0; i < count; ++i) issued[i] = issue(i, 0) ? 1 : 0;
    for (size_t i = 0; i < count; ++i)
        if (!issued[i]) issued[i] = issue(i, left()) ? 1 : 0;
    size_t unfinished = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!issued[i]) {
            ++unfinished;
            continue;
        }
        if (!finish(i, left())) ++unfinished;
    }
    return unfinished;
}

// The pipeline-creation counters of the executor's stats. A replay bumps every one of them again, so
// a run with one recovery used to report its pipelines twice; the replay's share is split off.
struct PipeCounters {
    uint64_t render = 0, compute = 0, v1_render = 0, v1_compute = 0;
    uint64_t async = 0;                       // handed to Dawn's worker threads
    uint64_t deferred = 0, deferred_built = 0;  // waited for a shader worker
    uint64_t auto_layout = 0, auto_layout_remap = 0;
};

inline PipeCounters pipe_counters_delta(const PipeCounters& before, const PipeCounters& after) {
    auto d = [](uint64_t b, uint64_t a) { return a > b ? a - b : uint64_t{0}; };
    PipeCounters r;
    r.render = d(before.render, after.render);
    r.compute = d(before.compute, after.compute);
    r.v1_render = d(before.v1_render, after.v1_render);
    r.v1_compute = d(before.v1_compute, after.v1_compute);
    r.async = d(before.async, after.async);
    r.deferred = d(before.deferred, after.deferred);
    r.deferred_built = d(before.deferred_built, after.deferred_built);
    r.auto_layout = d(before.auto_layout, after.auto_layout);
    r.auto_layout_remap = d(before.auto_layout_remap, after.auto_layout_remap);
    return r;
}

inline void pipe_counters_add(PipeCounters* into, const PipeCounters& d) {
    into->render += d.render;
    into->compute += d.compute;
    into->v1_render += d.v1_render;
    into->v1_compute += d.v1_compute;
    into->async += d.async;
    into->deferred += d.deferred;
    into->deferred_built += d.deferred_built;
    into->auto_layout += d.auto_layout;
    into->auto_layout_remap += d.auto_layout_remap;
}

// Accumulates what the recoveries recompiled. `settle` takes the counters before and after a replay and
// returns the ones the normal stats keep (those before it); the difference is added to `recompiled`.
struct RecoveryPipeAccount {
    PipeCounters recompiled;
    PipeCounters settle(const PipeCounters& before, const PipeCounters& after) {
        pipe_counters_add(&recompiled, pipe_counters_delta(before, after));
        return before;
    }
};

}  // namespace playgta6::gpu::native_exec
