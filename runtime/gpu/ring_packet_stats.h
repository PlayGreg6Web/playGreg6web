#pragma once

// Packet counts and packet redundancy at the GPU ring sink (#2419). The browser's WebGPU worker
// pays per packet / per WebGPU call rather than per byte, so this walks every batch handed to the
// ring and counts packets that a consumer could have done without:
//   - state packets (SetPipeline, SetComputePipeline, SetBindGroup2, SetVertexBuffer, SetIndexBuffer,
//     SetViewport, SetScissorRect, SetBlendConstant, SetStencilReference) whose payload repeats the
//     last one of the same kind (same slot / group) inside one render pass or one compute run;
//   - render passes with no draw, compute runs (dispatches between other packets) and the opcode
//     that ended a compute run that another dispatch follows (a pass split forced by the stream);
//   - CreateBindGroup2 with the same layout and entries as another create in the same present, and
//     bind groups created and destroyed inside one present;
//   - WriteBuffer packets that are small, or that directly follow a WriteBuffer to the same buffer
//     (contiguous or not);
//   - dispatches by source: the runtime registers the compute pipelines it creates for its own work
//     (indirect clamps, copies, twins, mesh stages, ...), any other pipeline is the title's.
// Device::present() logs one `[ring_packets]` line per `[ring_bytes]` window.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace playgta6::gpu::ring_packets {

inline constexpr size_t kOpcodeSlots = 64;
inline constexpr uint32_t kSmallWriteBytes = 256;

// Who a DispatchCompute / DispatchIndirect works for, by the compute pipeline bound at the sink.
enum class DispatchSource : uint8_t {
    Guest = 0,          // the title's compute shaders (any pipeline not registered below)
    MeshStage,          // DispatchMesh emulation: the mesh shader's compute half
    IndirectClamp,      // ExecuteIndirect argument clamp passes
    IndirectConstants,  // ExecuteIndirect root-constant expansion passes
    BufferCopy,         // ro_pack / dyn-heap / home copies that stayed compute (same-buffer copies)
    StSpill,            // storage-texture spill clear / scatter
    UavClear,           // ClearUnorderedAccessView* on buffers
    DepthStencilTwin,   // depth / stencil twin copy in / out
    StorageConversion,  // storage redirect format conversion in / out
    TextureCopy,        // CopyTextureRegion through compute (retile / format)
    Count
};
inline constexpr size_t kDispatchSources = static_cast<size_t>(DispatchSource::Count);

const char* dispatch_source_name(DispatchSource s) noexcept;
// Thread-safe. A pipeline registered more than once keeps the last source.
void register_pipeline_source(uint32_t pipeline_id, DispatchSource s);
DispatchSource pipeline_source(uint32_t pipeline_id) noexcept;
void clear_pipeline_sources() noexcept;  // tests

struct Totals {
    uint64_t presents = 0;
    std::array<uint64_t, kOpcodeSlots> packets{};
    // Repeated state, per opcode (index = opcode): same payload as the last one of its kind in scope.
    std::array<uint64_t, kOpcodeSlots> repeated{};
    // SetBindGroup2 repeats with no pipeline change since the repeated set.
    uint64_t repeated_bind_same_pipeline = 0;
    uint64_t render_passes = 0;
    uint64_t empty_render_passes = 0;  // no draw between BeginRenderPass and EndRenderPass
    uint64_t compute_runs = 0;
    // Compute run ended by opcode N, and the next compute run started before any render pass.
    std::array<uint64_t, kOpcodeSlots> compute_split_by{};
    uint64_t bind_group_creates = 0;
    uint64_t bind_group_dup_content = 0;      // same layout + entries as a create earlier this present
    uint64_t bind_group_create_destroy = 0;   // created and destroyed in the same present
    uint64_t bind_group_set_once = 0;         // destroyed in its present after exactly one set
    uint64_t write_buffers = 0;
    uint64_t write_buffer_small = 0;          // data <= kSmallWriteBytes
    uint64_t write_buffer_same_dst_adjacent = 0;  // previous packet was a WriteBuffer to the same buffer
    uint64_t write_buffer_contiguous = 0;     // ... ending where this one starts
    std::array<uint64_t, kDispatchSources> dispatches_by_source{};
};

// Not thread-safe: fed and read under the device's submit lock.
class StreamStats {
public:
    StreamStats();
    // Walks a stream of complete packets; a truncated tail is ignored.
    void note_stream(const uint8_t* bytes, size_t n) noexcept;
    const Totals& totals() const noexcept { return t_; }

private:
    struct Slot {
        uint8_t len = 0xFF;  // 0xFF: nothing recorded in this scope
        uint8_t bytes[63];
    };
    struct CreatedSlot {
        uint32_t gen_sets = 0;  // top 30 bits = gen_, bottom 2 bits: 0/1/2 sets, 3 = tombstone
        uint32_t id = 0;
    };
    struct ContentSlot {
        uint64_t hash = 0;
        uint32_t gen = 0;
        uint32_t pad = 0;
    };

    void note_packet(uint16_t op, const uint8_t* payload, uint32_t len) noexcept;
    bool repeat(Slot& s, const uint8_t* payload, uint32_t len) noexcept;
    void reset_scope() noexcept;
    void end_compute_run(uint16_t op) noexcept;
    void end_present() noexcept;
    void record_created(uint32_t id) noexcept;
    void note_created_set(uint32_t id) noexcept;
    void note_created_destroy(uint32_t id) noexcept;
    void note_content_hash(uint64_t hash) noexcept;
    void rehash_created(size_t new_cap) noexcept;
    void rehash_contents(size_t new_cap) noexcept;

    Totals t_;
    bool in_render_pass_ = false;
    bool pass_has_draw_ = false;
    bool in_compute_run_ = false;
    bool scope_dirty_ = false;
    uint16_t pending_split_op_ = 0xFFFF;  // opcode that ended the last compute run (until a render pass)
    bool pipeline_changed_[8] = {};       // per bind group index: a SetPipeline since its last set
    Slot pipeline_;
    Slot compute_pipeline_;
    Slot viewport_;
    Slot scissor_;
    Slot blend_;
    Slot stencil_;
    Slot index_buffer_;
    std::array<Slot, 8> vertex_buffers_;
    std::array<Slot, 8> bind_groups_;
    bool last_was_write_ = false;
    uint32_t last_write_id_ = 0;
    uint64_t last_write_end_ = 0;
    uint32_t compute_pipeline_id_ = 0;  // last SetComputePipeline (kept across passes and copies)
    DispatchSource compute_source_ = DispatchSource::Guest;
    uint32_t gen_ = 1u;
    size_t created_live_ = 0;
    size_t created_used_ = 0;
    std::vector<CreatedSlot> created_table_;   // bind groups created this present (generation-stamped)
    size_t contents_count_ = 0;
    std::vector<ContentSlot> contents_table_;  // bind group content hashes this present (generation-stamped)
};

// Builds the per-window `[ring_packets]` line from cumulative totals.
class WindowReporter {
public:
    // Returns the line for the deltas since the previous call (the first call only arms it).
    std::string report(uint64_t presents, const Totals& t);

private:
    bool armed_ = false;
    uint64_t prev_presents_ = 0;
    Totals prev_{};
};

}  // namespace playgta6::gpu::ring_packets
