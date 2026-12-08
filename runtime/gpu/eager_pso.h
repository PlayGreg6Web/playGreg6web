#pragma once

// Eager PSO compile (#2419), opt-in: boot option `eager_pso` or env PG6_EAGER_PSO=1.
//
// Without it the WebGPU pipeline of a D3D12 PSO is created at the first draw / dispatch that uses it
// (GraphicsPso::resolve needs the draw-time variant; the compute packet waits in prepare_compute_dispatch),
// and its creation packet is a deferred device object that reaches the GPU worker only with that draw.
// Entering the world therefore starts hundreds of compiles in one frame. With it, CreateGraphicsPipelineState
// / CreateComputePipelineState resolve the most likely variant right away (the PSO's own RTV / DSV formats,
// sample count, primitive topology type and input layout with tight strides) and submit its creation packet
// at once; the worker compiles it as a speculative (not yet drawn) pipeline. A first draw with the same
// pipeline key then finds the pipeline already created. First uses are counted as hit / miss, with the key
// parts that differed on a miss, and logged as `[eager_pso]` lines.
//
// The title creates its whole PSO library at boot (~57k pipelines, ~1k ever drawn), so requests are capped:
// at most `max_outstanding` eager pipelines may be sent and not yet drawn / dispatched. A PSO created at the
// cap sends nothing (dropped) and compiles lazily at its first draw as without eager_pso. The worker compiles
// them as speculative (lowest priority, behind DEMAND compiles). After a WebGPU device recovery
// (note_device_recovered, called on each gpu/device_generation.h bump once configure() ran) a not yet drawn
// eager pipeline is requested again by its first draw.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "gpu/pso_cache.h"

namespace playgta6::gpu::eager_pso {

inline constexpr uint32_t kDefaultMaxOutstanding = 64;
inline constexpr uint64_t kWindowMs = 10000;  // `[eager_pso] window` line period

struct Options {
    bool enabled = false;
    std::function<void(const std::string&)> log;  // `[eager_pso]` lines (null = silent)
    uint32_t max_outstanding = kDefaultMaxOutstanding;
};
void configure(Options options);
bool enabled() noexcept;

// Graphics key parts that differ between the eager key and the key of the first draw (MissBits).
namespace MissBits {
inline constexpr uint32_t Targets = 1u << 0;      // color target formats / count / blend
inline constexpr uint32_t Depth = 1u << 1;        // depth-stencil format or state (read-only DSV)
inline constexpr uint32_t Primitive = 1u << 2;    // topology / strip index format
inline constexpr uint32_t Multisample = 1u << 3;  // sample count / mask
inline constexpr uint32_t Vertex = 1u << 4;       // vertex buffer strides (IASetVertexBuffers)
inline constexpr uint32_t Other = 1u << 5;        // another existing pipeline (no key at hand) or other fields
inline constexpr uint32_t Count = 6;
}  // namespace MissBits

// The variant a draw with the PSO's own state would resolve: bound targets equal to the PSO's RTV / DSV
// formats and sample count, the topology type's list topology, no strip index format and the tight
// vertex strides (bound strides equal to them give the same key).
pso::PipelineVariantState predicted_variant(const pso::GraphicsPsoTranslation& t) noexcept;
uint32_t key_diff(const pso::GraphicsPipelineKey& eager, const pso::GraphicsPipelineKey& actual) noexcept;

// Outstanding eager requests (sent, not drawn yet): try_reserve() takes a slot below the cap, else counts a
// drop and returns false; release() gives it back (first use, PSO destroyed, nothing sent after all).
bool try_reserve() noexcept;
void release() noexcept;
// The GPU worker recovered from a device loss (wgpu_recovery_gen.js generation): eager pipelines sent before
// it are requested again by their first draw / dispatch (Mark::claim_rerequest).
void note_device_recovered();
uint32_t recovery_generation() noexcept;

// Per PSO: the pipeline resolved at creation and whether its first use was counted.
class Mark {
public:
    Mark() = default;
    Mark(const Mark&) = delete;
    Mark& operator=(const Mark&) = delete;
    ~Mark();
    // `sent`: this PSO's request went out (holds an outstanding slot, may need a re-request after recovery).
    void set(uint32_t pipeline_id, const pso::GraphicsPipelineKey* key, bool sent);
    uint32_t pipeline_id() const noexcept { return pipeline_id_; }
    const pso::GraphicsPipelineKey* key() const noexcept { return key_.get(); }
    // True once, at the first use of a PSO that has an eager pipeline (releases its outstanding slot).
    bool first_use() noexcept;
    // True once per device recovery when a use reaches `pipeline_id`, the eager pipeline this PSO sent
    // before the recovery and not yet drawn: the caller emits its creation packet again.
    bool claim_rerequest(uint32_t pipeline_id) noexcept;
    // Lock-free compute creation claim fast-path (#2419): compares against `recovery_generation() + 1`
    // so device recovery automatically invalidates every PSO without iterating all PSOs.
    bool is_compute_claimed(uint32_t gen) const noexcept {
        return compute_claimed_gen_.load(std::memory_order_acquire) == uint64_t{gen} + 1u;
    }
    void mark_compute_claimed(uint32_t gen) noexcept {
        compute_claimed_gen_.store(uint64_t{gen} + 1u, std::memory_order_release);
    }

private:
    uint32_t pipeline_id_ = 0;
    std::unique_ptr<pso::GraphicsPipelineKey> key_;
    std::atomic<bool> used_{false};
    std::atomic<bool> outstanding_{false};
    std::atomic<uint32_t> generation_{0};  // recovery_generation() when sent (meaningful while outstanding)
    std::atomic<uint64_t> compute_claimed_gen_{0};  // recovery_generation() + 1 once claimed
};

struct Stats {
    uint64_t emitted_graphics = 0;  // creation packets submitted at PSO creation
    uint64_t emitted_compute = 0;
    uint64_t shared = 0;   // the PSO's predicted pipeline already existed (another PSO, an earlier draw)
    uint64_t skipped = 0;  // no pipeline could be predicted (unknown shader, fatal key)
    uint64_t dropped = 0;  // not sent: max_outstanding requests were waiting for their first draw
    uint64_t rerequested = 0;  // sent again after a device recovery
    uint64_t outstanding = 0;
    uint64_t recoveries = 0;
    uint64_t first_uses = 0;
    uint64_t hit = 0;      // the first draw / dispatch used the eager pipeline
    uint64_t miss = 0;     // it needed another pipeline
    uint64_t miss_by[MissBits::Count] = {};
};

void note_emitted(bool compute) noexcept;
void note_shared() noexcept;
void note_skipped() noexcept;
void note_rerequested() noexcept;
// First draw of a PSO with an eager pipeline: `pipeline_id` is the pipeline the draw resolved, `created_key`
// its key when the draw created it (null when it already existed).
void note_graphics_first_use(const Mark& mark, uint32_t pipeline_id, const pso::GraphicsPipelineKey* created_key);
// First dispatch: `hit` = the dispatch did not have to create the pipeline.
void note_compute_first_use(bool hit);
Stats stats() noexcept;
std::string stats_line();  // "[eager_pso] emitted=... hit=... miss=..."
// "[eager_pso] window ms=... sent=... dropped=... hit=... miss=..." for the counts since the previous window
// line; logged every kWindowMs while eager_pso counts anything.
std::string window_line(uint64_t window_ms);
void reset_stats() noexcept;  // tests

}  // namespace playgta6::gpu::eager_pso
