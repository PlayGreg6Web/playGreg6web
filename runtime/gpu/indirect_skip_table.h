// Why ExecuteIndirect calls (draws, dispatches and emulated mesh dispatches) were skipped, by
// reason, with the first few calls of each reason described (signature kind, argument / count
// buffer ids and offsets, max count, pipeline hash), for the boot report and browser diagnostics
// (#2419). Both the D3D12 layer (signature / argument checks) and the state bridge (pipeline and
// binding preparation) name their reason; executions and commands cut over the command limit are
// counted beside them. Only skip paths take the mutex; executions count with relaxed atomics.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace playgta6::gpu {

enum class IndirectSkipReason : uint8_t {
    None,
    // D3D12 layer (d3d12_xs_xbox.cpp CommandList::ExecuteIndirect)
    NullSignature,
    UnsupportedSignature,     // work argument is not draw / indexed draw / dispatch / mesh / Xbox 105
    MeshNoPipeline,           // DispatchMesh signature without a resolved emulated mesh pipeline bound
    Type105NoPipeline,        // Xbox 105 signature with neither a resolved mesh nor compute pipeline
    SigVertexIndexViewArg,    // per-command vertex / index buffer view argument
    SigRootViewArg,           // per-command root CBV / SRV / UAV address argument
    SigOtherArg,              // another non-constant argument before the work argument
    SigTooManyConstants,      // more root-constant arguments than kMaxIndirectRootConstants
    SigMeshConstants,         // root-constant arguments on a mesh dispatch signature
    SigArgCountMismatch,      // several arguments but none expressed (argument list not parsed)
    StrideTooSmall,
    ArgsUnresolved,           // argument buffer null or not a buffer
    ArgsMisaligned,
    CountUnresolved,          // count buffer pointer given but null or not a buffer
    CountMisaligned,
    PipelineUnresolved,       // bound pipeline state's shader module unknown
    RectListPerVertex,        // rect-list draw with per-vertex input (GPU counts cannot be expanded)
    // State bridge (state_bridge.cpp CommandListBridge::ExecuteIndirect)
    BridgeNotWritable,
    BridgeBadConstants,
    BridgeBadArgs,
    BridgeConstantsTooLarge,
    BridgeMeshNoPipeline,
    BridgeMeshNotMaterialized,
    BridgeNoComputePipeline,
    BridgeNoGraphicsPipeline,
    BridgeNoIndexBuffer,
    BridgeConstantsEmitFailed,
    BridgeMeshPrepareFailed,
    BridgeRenderPrepareFailed,
    BridgeComputePrepareFailed,
    BridgeRtSkipped,          // RT-class dispatch skipped (rt_enabled off, or the arena refused it)
    BridgeNullStorage,        // dispatch with a null writable storage binding (backlog 39)
    Count
};

inline constexpr size_t kIndirectSkipReasons = static_cast<size_t>(IndirectSkipReason::Count);

const char* indirect_skip_reason_name(IndirectSkipReason r);

// IndirectKind of the execution as the D3D12 layer read it (None: not established yet).
enum class IndirectSkipKind : uint8_t { None, Draw, DrawIndexed, Dispatch, DispatchMesh, Count };

struct IndirectSkipSample {
    IndirectSkipReason reason = IndirectSkipReason::None;
    IndirectSkipKind kind = IndirectSkipKind::None;
    uint32_t signature_type = 0xFFFFFFFFu;  // D3D12_INDIRECT_ARGUMENT_TYPE of the work argument
    uint32_t signature_args = 0;
    uint32_t stride = 0;
    uint32_t constants = 0;
    uint32_t args_buffer = 0;  // bridge resource ids (0: none / unresolved)
    uint32_t count_buffer = 0;
    uint64_t args_offset = 0;
    uint64_t count_offset = 0;
    uint64_t args_pointer = 0;  // guest interface pointers as passed
    uint64_t count_pointer = 0;
    uint32_t max_count = 0;
    uint64_t pipeline_hash = 0;  // first shader identity of the bound pipeline state (0: none)
};

class IndirectSkipTable {
public:
    static constexpr size_t kSamplesPerReason = 4;

    void record(const IndirectSkipSample& s);
    void note_executed(IndirectSkipKind kind, uint64_t commands, uint64_t truncated) {
        executed_[static_cast<size_t>(kind)].fetch_add(1, std::memory_order_relaxed);
        commands_.fetch_add(commands, std::memory_order_relaxed);
        if (truncated != 0) {
            truncated_executions_.fetch_add(1, std::memory_order_relaxed);
            truncated_commands_.fetch_add(truncated, std::memory_order_relaxed);
        }
    }
    uint64_t count(IndirectSkipReason r) const;
    uint64_t skipped() const;
    uint64_t executed(IndirectSkipKind kind) const {
        return executed_[static_cast<size_t>(kind)].load(std::memory_order_relaxed);
    }
    std::vector<IndirectSkipSample> samples() const;
    void reset();

    // {"skipped":N,"executed":{"draw":..,...},"commands":N,"truncated_executions":N,
    //  "truncated_commands":N,"oversize_dispatch":{indirect_split::report_json},"skipped_by_kind":{...},"reasons":{"<reason>":N,...} (non-zero, by count),
    //  "samples":[{reason,kind,sig_type,sig_args,stride,constants,args_buffer,args_offset,
    //              count_buffer,count_offset,max_count,pipeline}, ...]}
    std::string json() const;

private:
    mutable std::mutex mu_;
    std::array<uint64_t, kIndirectSkipReasons> counts_{};
    std::array<uint64_t, static_cast<size_t>(IndirectSkipKind::Count)> skipped_by_kind_{};
    std::array<uint8_t, kIndirectSkipReasons> sampled_{};
    std::vector<IndirectSkipSample> samples_;
    std::array<std::atomic<uint64_t>, static_cast<size_t>(IndirectSkipKind::Count)> executed_{};
    std::atomic<uint64_t> commands_{0};
    std::atomic<uint64_t> truncated_executions_{0};
    std::atomic<uint64_t> truncated_commands_{0};
};

IndirectSkipTable& indirect_skip_table();

}  // namespace playgta6::gpu
