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

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "gpu/pso_cache.h"

namespace playgta6::gpu::eager_pso {

struct Options {
    bool enabled = false;
    std::function<void(const std::string&)> log;  // `[eager_pso]` lines (null = silent)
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

// Per PSO: the pipeline resolved at creation and whether its first use was counted.
class Mark {
public:
    void set(uint32_t pipeline_id, const pso::GraphicsPipelineKey* key);
    uint32_t pipeline_id() const noexcept { return pipeline_id_; }
    const pso::GraphicsPipelineKey* key() const noexcept { return key_.get(); }
    // True once, at the first use of a PSO that has an eager pipeline.
    bool first_use() noexcept {
        return pipeline_id_ != 0 && !used_.load(std::memory_order_relaxed) && !used_.exchange(true);
    }

private:
    uint32_t pipeline_id_ = 0;
    std::unique_ptr<pso::GraphicsPipelineKey> key_;
    std::atomic<bool> used_{false};
};

struct Stats {
    uint64_t emitted_graphics = 0;  // creation packets submitted at PSO creation
    uint64_t emitted_compute = 0;
    uint64_t shared = 0;   // the PSO's predicted pipeline already existed (another PSO, an earlier draw)
    uint64_t skipped = 0;  // no pipeline could be predicted (unknown shader, fatal key)
    uint64_t first_uses = 0;
    uint64_t hit = 0;      // the first draw / dispatch used the eager pipeline
    uint64_t miss = 0;     // it needed another pipeline
    uint64_t miss_by[MissBits::Count] = {};
};

void note_emitted(bool compute) noexcept;
void note_shared() noexcept;
void note_skipped() noexcept;
// First draw of a PSO with an eager pipeline: `pipeline_id` is the pipeline the draw resolved, `created_key`
// its key when the draw created it (null when it already existed).
void note_graphics_first_use(const Mark& mark, uint32_t pipeline_id, const pso::GraphicsPipelineKey* created_key);
// First dispatch: `hit` = the dispatch did not have to create the pipeline.
void note_compute_first_use(bool hit);
Stats stats() noexcept;
std::string stats_line();  // "[eager_pso] emitted=... hit=... miss=..."
void reset_stats() noexcept;  // tests

}  // namespace playgta6::gpu::eager_pso
