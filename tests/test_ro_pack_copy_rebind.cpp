// A run of ro_pack copies that goes out as CopyBuffer packets (kGpuOpcodeCopyBuffer, #2419) leaves the
// open compute pass's pipeline and bind groups alone: the consumer ends the pass around the run and
// reopens it with the same state (web/workers/wgpu_pass_buffer_copy_ops.js), so the next dispatch sets
// only what changed. Copies that are compute dispatches (packets off) still replace pipeline and
// group 0, and the stage sets them again. Synthetic streams through CommandListBridge.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/state_bridge.h"
#include "gpu/state_bridge_mesh_indirect.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace pso = playgta6::gpu::pso;
namespace d3d = playgta6::gpu::d3d12_state;

struct Packet {
    GpuOpcode opcode{};
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t from = 0) {
    std::vector<Packet> out;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        off += sizeof(h);
        out.push_back({static_cast<GpuOpcode>(h.opcode), {enc.data() + off, enc.data() + off + h.payload_bytes}});
        off += h.payload_bytes;
    }
    return out;
}

template <typename T>
T pod(const Packet& p) {
    T v{};
    if (p.payload.size() >= sizeof(T)) {
        std::memcpy(&v, p.payload.data(), sizeof(T));
    }
    return v;
}

struct Counts {
    uint32_t set_pipeline = 0;
    uint32_t set_group0 = 0;  // SetBindGroup2 of group 0
    uint32_t copy_packets = 0;
    uint32_t dispatches = 0;
    std::vector<uint32_t> pipelines;  // SetComputePipeline ids in order
};

Counts count(const std::vector<Packet>& pkts) {
    Counts c;
    for (const Packet& p : pkts) {
        switch (p.opcode) {
        case GpuOpcode::SetComputePipeline:
            ++c.set_pipeline;
            c.pipelines.push_back(pod<GpuSetComputePipelinePayload>(p).pipeline_id);
            break;
        case GpuOpcode::SetBindGroup2:
            c.set_group0 += pod<GpuSetBindGroup2Payload>(p).group_index == 0u ? 1u : 0u;
            break;
        case GpuOpcode::DispatchCompute:
            ++c.dispatches;
            break;
        default:
            c.copy_packets += static_cast<uint16_t>(p.opcode) == static_cast<uint16_t>(kGpuOpcodeCopyBuffer) ? 1u : 0u;
            break;
        }
    }
    return c;
}

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, uint8_t binding_type) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = GpuShaderStageBits::Compute;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    e.binding_type = binding_type;
    return e;
}

d3d::ShaderBinding join(uint32_t binding, d3d::DescriptorRangeType cls, uint32_t reg, bool root_constants = false) {
    d3d::ShaderBinding b;
    b.binding = binding;
    b.register_class = cls;
    b.shader_register = reg;
    b.root_constants = root_constants;
    return b;
}

constexpr auto kUniform = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
constexpr auto kReadOnly = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);

// [0] table CBV, [1] table SRV, [2] root constants, [3] root CBV: 4 ro_pack copies per dispatch.
std::vector<bridge::LayoutBinding> ro_pack_entries() {
    std::vector<bridge::LayoutBinding> out(4);
    out[0].entry = layout_entry(0, kUniform);
    out[0].entry.min_binding_size = 64;
    out[0].join = join(0, d3d::DescriptorRangeType::Cbv, 0);
    out[1].entry = layout_entry(1, kReadOnly);
    out[1].join = join(1, d3d::DescriptorRangeType::Srv, 0);
    out[2].entry = layout_entry(2, kUniform);
    out[2].join = join(2, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true);
    out[3].entry = layout_entry(3, kUniform);
    out[3].entry.min_binding_size = 128;
    out[3].join = join(3, d3d::DescriptorRangeType::Cbv, 2);
    return out;
}

struct Scene {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device;
    d3d::DescriptorHeap* srv_heap = nullptr;
    d3d::RootSignature sig;
    std::unique_ptr<bridge::ComputePipelineState> cs_a, cs_b;
    gpu::CommandEncoder enc;
    std::unique_ptr<bridge::CommandListBridge> list;

    static bridge::BridgeOptions options() {
        bridge::BridgeOptions o;
        auto next = std::make_shared<uint32_t>(30000);
        o.id_allocator = [next] { return (*next)++; };
        o.share_bind_groups = true;
        o.root_constant_ring_bytes = 1u << 20;
        o.ro_pack_pool.initial_slab_bytes = 4096;
        o.ro_pack_pool.max_slab_bytes = 8192;
        o.ro_pack_pool.max_slabs = 2;
        o.ro_pack_pool.max_total_bytes = 16384;
        return o;
    }

    Scene() : device(heaps, options(), &states) {
        d3d::DescriptorHeapDesc hd;
        hd.type = d3d::DescriptorHeapType::CbvSrvUav;
        hd.num_descriptors = 8;
        hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
        CHECK(heaps.create_heap(hd, &srv_heap) == d3d::Status::Ok);

        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc tbl{};
        tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r_cbv{};
        r_cbv.range_type = d3d::DescriptorRangeType::Cbv;
        d3d::DescriptorRangeDesc r_srv{};
        r_srv.range_type = d3d::DescriptorRangeType::Srv;
        tbl.ranges = {r_cbv, r_srv};
        d3d::RootParameterDesc rc{};
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.shader_register = 1;
        rc.num_32bit_values = 4;
        d3d::RootParameterDesc rcbv{};
        rcbv.parameter_type = d3d::RootParameterType::Cbv;
        rcbv.shader_register = 2;
        rsd.parameters = {tbl, rc, rcbv};
        CHECK(d3d::RootSignature::build(rsd, &sig).ok());

        device.register_buffer(401, 0x100000ull, 512u);
        device.register_buffer(402, 0x200000ull, 128u);
        device.register_buffer(403, 0x300000ull, 512u);
        d3d::ConstantBufferViewDesc cbv{0x100100ull, 256u};
        CHECK(heaps.create_constant_buffer_view(&cbv, srv_heap->cpu_handle(0)) == d3d::Status::Ok);
        d3d::ViewDesc srv{};
        srv.dimension = d3d::ViewDimension::Buffer;
        srv.flags = d3d::BufferViewFlags::Raw;
        srv.first_element = 4;
        srv.num_elements = 8;
        CHECK(heaps.create_shader_resource_view(402, &srv, srv_heap->cpu_handle(1)) == d3d::Status::Ok);

        cs_a = make_pso(0x5601ull, 801);
        cs_b = make_pso(0x5602ull, 802);
        list = std::make_unique<bridge::CommandListBridge>(device, enc);
        d3d::DescriptorHeap* heaps_bound[] = {srv_heap};
        CHECK(list->SetDescriptorHeaps(1, heaps_bound) == d3d::Status::Ok);
        CHECK(list->SetComputeRootSignature(&sig) == d3d::Status::Ok);
        CHECK(list->SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
        CHECK(list->SetComputeRootConstantBufferView(2, 0x300000ull) == d3d::Status::Ok);
    }

    std::unique_ptr<bridge::ComputePipelineState> make_pso(uint64_t cs, uint32_t module) {
        device.register_shader_module(cs, module);
        bridge::PipelineLayoutDesc pl{};
        pl.groups.resize(1);
        pl.ro_pack = true;
        pl.ro_pack_visibility = GpuShaderStageBits::Compute;
        pl.ro_pack_entries = ro_pack_entries();
        device.register_pipeline_layout(cs, 0, pl);
        pso::D3D12ComputePsoDesc desc{};
        desc.cs = cs;
        auto state = device.create_compute_pipeline_state(desc, &sig);
        CHECK(state != nullptr && state->diagnostics() == 0);
        return state;
    }

    // One Dispatch with root constants `v` (each call packs fresh ro_pack copies); its packets.
    std::vector<Packet> dispatch(bridge::ComputePipelineState* state, uint32_t v) {
        const size_t mark = enc.size();
        const uint32_t rc[4] = {v, v + 1u, v + 2u, v + 3u};
        CHECK(list->SetComputeRoot32BitConstants(1, 4, rc, 0) == d3d::Status::Ok);
        list->SetComputePipelineState(state);
        list->Dispatch(4, 1, 1);
        return decode(enc, mark);
    }
};

// Packets on: the copies are CopyBuffer packets, the stage's pipeline and group 0 are set once.
void test_packet_copies_keep_pass_state() {
    gpu::ro_pack::set_copy_buffer_packet(true);
    Scene s;
    const Counts d1 = count(s.dispatch(s.cs_a.get(), 10));
    CHECK(d1.copy_packets >= 4u);  // header + entry copies
    CHECK(d1.set_pipeline == 1u);  // the stage's; the copy pipeline is never set
    CHECK(d1.set_group0 == 1u);
    CHECK(d1.dispatches == 1u);    // the consumer's only

    // Same pipeline, other root constants: copies run again, nothing of the stage is sent again.
    const Counts d2 = count(s.dispatch(s.cs_a.get(), 20));
    CHECK(d2.copy_packets >= 4u);
    CHECK(d2.set_pipeline == 0u);
    CHECK(d2.set_group0 == 0u);
    CHECK(d2.dispatches == 1u);
    const Counts d3 = count(s.dispatch(s.cs_a.get(), 30));
    CHECK(d3.set_pipeline == 0u && d3.set_group0 == 0u && d3.dispatches == 1u);

    // Another pipeline: the changed state is sent (never a dispatch under the wrong pipeline).
    const Counts d4 = count(s.dispatch(s.cs_b.get(), 40));
    CHECK(d4.copy_packets >= 4u);
    CHECK(d4.set_pipeline == 1u);
    CHECK(d4.pipelines.size() == 1u && d4.pipelines[0] != d1.pipelines[0]);
    CHECK(d4.dispatches == 1u);

    // Back to the first one: set again, once.
    const Counts d5 = count(s.dispatch(s.cs_a.get(), 50));
    CHECK(d5.set_pipeline == 1u && d5.pipelines.size() == 1u && d5.pipelines[0] == d1.pipelines[0]);
    CHECK(s.list->stats().ro_pack_dispatches == 5u);
    gpu::ro_pack::set_copy_buffer_packet(false);
}

// Packets off: the copies are compute dispatches that replace pipeline and group 0 of the open pass,
// so every stage dispatch sets them again.
void test_copy_dispatches_still_rebind() {
    gpu::ro_pack::set_copy_buffer_packet(false);
    Scene s;
    uint32_t stage_pipeline = 0;
    for (uint32_t i = 0; i < 3u; ++i) {
        const Counts d = count(s.dispatch(s.cs_a.get(), 10u * (i + 1u)));
        CHECK(d.copy_packets == 0u);
        CHECK(d.dispatches >= 5u);     // the header and entry copies, then the consumer's
        CHECK(d.set_pipeline >= 2u);   // the copy pipeline, then the stage's again
        CHECK(d.set_group0 >= 2u);
        CHECK(!d.pipelines.empty());
        if (stage_pipeline == 0u && !d.pipelines.empty()) {
            stage_pipeline = d.pipelines.back();
        }
        CHECK(!d.pipelines.empty() && d.pipelines.back() == stage_pipeline);
    }
}

// After helper dispatches the stage's groups are set again from their records. A record dropped meanwhile
// (bind group retired) leaves the helper's group in that slot, so the stage's groups are looked up again;
// runtime-owned groups (bound by the caller) never ask for that.
void test_dropped_record_needs_rebuild() {
    struct Bound {
        uint32_t bind_group_id = 0;
    };
    struct Layout {
        bool runtime_owned = false;
    };
    Layout user, runtime;
    runtime.runtime_owned = true;
    const std::vector<const Layout*> three = {&user, &user, &user};
    const std::vector<const Layout*> with_runtime = {&user, &user, &user, &runtime};
    CHECK(!bridge::compute_groups_need_rebuild(std::vector<Bound>{{7}, {8}, {9}}, three));
    CHECK(bridge::compute_groups_need_rebuild(std::vector<Bound>{{0}, {8}, {9}}, three));  // group 0 dropped
    CHECK(bridge::compute_groups_need_rebuild(std::vector<Bound>{{7}, {0}, {9}}, three));
    CHECK(bridge::compute_groups_need_rebuild(std::vector<Bound>{{7}, {8}}, three));  // never recorded
    CHECK(!bridge::compute_groups_need_rebuild(std::vector<Bound>{{7}, {8}, {9}, {0}}, with_runtime));
    CHECK(!bridge::compute_groups_need_rebuild(std::vector<Bound>{{7}, {8}, {9}}, with_runtime));
}

}  // namespace

int main() {
    test_packet_copies_keep_pass_state();
    test_copy_dispatches_still_rebind();
    test_dropped_record_needs_rebuild();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_ro_pack_copy_rebind: ok");
    return 0;
}
