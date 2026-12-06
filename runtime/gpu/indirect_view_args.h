#pragma once

// CPU-visible ExecuteIndirect expansion for command signatures containing view / root-view
// arguments (VB, IB, root CBV/SRV/UAV, and inline root constants) before Draw / DrawIndexed /
// Dispatch / DispatchMesh (#2419, R3 Path B).
//
// WebGPU cannot bind vertex/index buffers or root views from GPU-only indirect buffers. When the
// argument buffer (and optional count buffer) resides in CPU-readable guest memory and has not
// been written by the GPU, this module parses each command record from guest memory, applies its
// per-command view/constant bindings via caller callbacks, and issues the work command.
// GPU-written or non-CPU-visible argument buffers continue to use the existing GPU-indirect clamp
// (or skip) path.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

#include "gpu/d3d12_guest_objects.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu::d3d12_guest {
class CommandList;
class PipelineState;
class Resource;
}  // namespace playgta6::gpu::d3d12_guest

namespace playgta6::gpu::indirect_view_args {

// Safety cap on commands expanded per CPU-visible ExecuteIndirect call.
inline constexpr uint32_t kMaxExpandedCommands = 4096u;

struct VertexBufferArg {
    uint32_t slot = 0;
    uint64_t buffer_location = 0;
    uint32_t size_in_bytes = 0;
    uint32_t stride_in_bytes = 0;
    uint64_t guest_va = 0;  // guest address of the 16-byte GuestVertexBufferView in the args buffer
};

struct IndexBufferArg {
    uint64_t buffer_location = 0;
    uint32_t size_in_bytes = 0;
    uint32_t format = 0;    // DXGI_FORMAT (57 = R16_UINT, 42 = R32_UINT)
    uint64_t guest_va = 0;  // guest address of the 16-byte GuestIndexBufferView in the args buffer
};

struct ConstantArg {
    uint32_t root_parameter = 0;
    uint32_t dest_word = 0;
    uint32_t num_words = 0;
    uint64_t guest_va = 0;            // guest address of the num_words * 4 bytes in the args buffer
    const uint32_t* words = nullptr;  // host pointer to the parsed words (valid during callback)
};

struct DrawArgs {
    uint32_t vertex_count_per_instance = 0;
    uint32_t instance_count = 0;
    uint32_t start_vertex_location = 0;
    uint32_t start_instance_location = 0;
};

struct DrawIndexedArgs {
    uint32_t index_count_per_instance = 0;
    uint32_t instance_count = 0;
    uint32_t start_index_location = 0;
    int32_t base_vertex_location = 0;
    uint32_t start_instance_location = 0;
};

struct DispatchArgs {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
};

struct SignatureClassification {
    bool valid = false;
    bool has_vertex_or_index_view = false;
    bool has_root_view = false;
    bool has_constants = false;
    bool has_unsupported_arg = false;
    uint32_t pre_work_bytes = 0;
    uint32_t work_bytes = 0;

    uint32_t min_stride() const noexcept { return pre_work_bytes + work_bytes; }
    bool needs_cpu_view_expansion() const noexcept { return has_vertex_or_index_view || has_root_view; }
};

// Classifies the pre-work arguments of a command signature and computes the packed record size.
SignatureClassification classify_signature(std::span<const d3d12_guest::CommandSignature::Arg> args,
                                           bridge::IndirectKind work_kind) noexcept;

// Callbacks invoked in command order for each non-degenerate command record parsed from guest memory.
struct ApplyCallbacks {
    // Guest memory reader (defaults to guest::com::read_guest when empty).
    std::function<bool(uint64_t guest_va, void* dst, size_t bytes)> read_guest;

    // State-setting callbacks (invoked in signature argument order before the work callback).
    std::function<void(const VertexBufferArg&)> set_vertex_buffer;
    std::function<void(const IndexBufferArg&)> set_index_buffer;
    std::function<void(const ConstantArg&)> set_constants;
    std::function<void(uint32_t root_parameter, uint64_t gpu_va)> set_root_cbv;
    std::function<void(uint32_t root_parameter, uint64_t gpu_va)> set_root_srv;
    std::function<void(uint32_t root_parameter, uint64_t gpu_va)> set_root_uav;

    // Work callbacks (exactly one invoked per non-degenerate command based on work_kind).
    std::function<void(const DrawArgs&)> draw;
    std::function<void(const DrawIndexedArgs&)> draw_indexed;
    std::function<void(const DispatchArgs&)> dispatch;
    std::function<void(const DispatchArgs&)> dispatch_mesh;
};

struct ParseRequest {
    std::span<const d3d12_guest::CommandSignature::Arg> args;
    bridge::IndirectKind work_kind = bridge::IndirectKind::Draw;
    uint32_t byte_stride = 0;
    uint32_t max_count = 0;
    uint64_t args_cpu_va = 0;
    uint64_t args_buffer_size = 0;
    uint64_t args_offset = 0;
    bool has_count_buffer = false;
    uint64_t count_cpu_va = 0;
    uint64_t count_buffer_size = 0;
    uint64_t count_offset = 0;
};

struct ParseResult {
    bool ok = false;                  // false on unreadable guest memory or invalid request parameters
    uint32_t commands_read = 0;       // command slots inspected (<= effective count)
    uint32_t commands_issued = 0;     // non-degenerate work commands dispatched
    uint32_t commands_truncated = 0;  // commands dropped due to buffer bounds or kMaxExpandedCommands
};

// Parses each command from a CPU-readable argument buffer (and optional CPU-readable count buffer),
// applies per-command VB/IB/root-CBV/SRV/UAV/constant arguments, and invokes the work callback.
ParseResult parse_and_apply(const ParseRequest& req, const ApplyCallbacks& cb);

// Builds ApplyCallbacks wired to a guest CommandList's IA/root/draw/dispatch methods.
ApplyCallbacks make_command_list_callbacks(d3d12_guest::CommandList& cl,
                                           bool graphics,
                                           std::function<void(const DispatchArgs&)> dispatch_mesh);

struct CpuIndirectOutcome {
    enum class Status : uint8_t { Executed, ZeroCount, Skipped };
    Status status = Status::Skipped;
    d3d12_guest::xbox::Counter skip_counter = d3d12_guest::xbox::Counter::IndirectSkipped;
    IndirectSkipReason skip_reason = IndirectSkipReason::None;
    uint32_t commands_issued = 0;
    uint32_t commands_truncated = 0;
};

struct CpuIndirectCall {
    d3d12_guest::CommandList& list;
    const SignatureClassification& cls;
    std::span<const d3d12_guest::CommandSignature::Arg> sig_args;
    bridge::IndirectKind kind = bridge::IndirectKind::Draw;
    uint32_t byte_stride = 0;
    uint32_t max_count = 0;
    const d3d12_guest::Resource* args = nullptr;
    uint64_t args_offset = 0;
    uint64_t count_pointer = 0;
    const d3d12_guest::Resource* count = nullptr;
    uint64_t count_offset = 0;
    const d3d12_guest::PipelineState* pso = nullptr;
    bool rect_list_unsupported = false;
    std::function<void(const DispatchArgs&)> dispatch_mesh;
};

// Validates CPU readability / bounds and expands a view-argument ExecuteIndirect on `call.list`.
CpuIndirectOutcome execute_cpu_view_indirect(const CpuIndirectCall& call);

}  // namespace playgta6::gpu::indirect_view_args
