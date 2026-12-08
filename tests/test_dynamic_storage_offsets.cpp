#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>
#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/descriptor_words.h"
#include "gpu/dynamic_cbv_offsets.h"
#include "gpu/eager_pso.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) { std::fprintf(stderr, "FAIL [test_dynamic_storage_offsets.cpp:%d]: %s\n", line, expr); ++g_failures; }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace dyn = playgta6::gpu::dynamic_cbv;
namespace pso = playgta6::gpu::pso;
namespace d3d = playgta6::gpu::d3d12_state;

constexpr uint8_t kUniform = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
constexpr uint8_t kRo = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
constexpr uint8_t kRw = static_cast<uint8_t>(GpuBufferBindingType::Storage);

struct Packet { GpuOpcode opcode{}; std::vector<uint8_t> payload; };
std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t from = 0) {
    std::vector<Packet> out;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{}; std::memcpy(&h, enc.data() + off, sizeof(h)); off += sizeof(h);
        Packet p{static_cast<GpuOpcode>(h.opcode), {}};
        p.payload.assign(enc.data() + off, enc.data() + off + h.payload_bytes);
        off += h.payload_bytes; out.push_back(std::move(p));
    }
    CHECK(off == enc.size()); return out;
}
template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    T v{}; CHECK(p.payload.size() >= offset + sizeof(T));
    if (p.payload.size() >= offset + sizeof(T)) std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    return v;
}
struct DecodedSetBg { uint32_t group_index = 0, bind_group_id = 0; std::vector<uint32_t> dyn_offsets; };
struct DecodedCreateBg { uint32_t id = 0, layout_id = 0; std::vector<GpuBindGroupEntry2> entries; };
std::vector<DecodedSetBg> collect_sets(const std::vector<Packet>& pkts) {
    std::vector<DecodedSetBg> out;
    for (const Packet& p : pkts) {
        if (p.opcode != GpuOpcode::SetBindGroup2) continue;
        const auto h = pod<GpuSetBindGroup2Payload>(p);
        DecodedSetBg s{h.group_index, h.bind_group_id, std::vector<uint32_t>(h.dynamic_offset_count)};
        for (uint32_t i = 0; i < h.dynamic_offset_count; ++i) s.dyn_offsets[i] = pod<uint32_t>(p, sizeof(h) + size_t{i} * 4u);
        out.push_back(std::move(s));
    }
    return out;
}
std::vector<DecodedCreateBg> collect_creates(const std::vector<Packet>& pkts) {
    std::vector<DecodedCreateBg> out;
    for (const Packet& p : pkts) {
        if (p.opcode != GpuOpcode::CreateBindGroup2) continue;
        const auto h = pod<GpuCreateBindGroup2Payload>(p);
        DecodedCreateBg g{h.id, h.layout_id, std::vector<GpuBindGroupEntry2>(h.entry_count)};
        for (uint32_t i = 0; i < h.entry_count; ++i) g.entries[i] = pod<GpuBindGroupEntry2>(p, sizeof(h) + size_t{i} * sizeof(GpuBindGroupEntry2));
        out.push_back(std::move(g));
    }
    return out;
}
uint32_t count_op(const std::vector<Packet>& pkts, GpuOpcode op) {
    uint32_t n = 0; for (const Packet& p : pkts) n += (p.opcode == op) ? 1u : 0u; return n;
}
bridge::BridgeOptions make_options(uint32_t first_id, bool dyn_uniform = true, bool dyn_storage = true) {
    bridge::BridgeOptions o;
    auto next = std::make_shared<std::atomic<uint32_t>>(first_id);
    o.id_allocator = [next] { return next->fetch_add(1u); };
    o.share_bind_groups = true; o.dynamic_uniform_offsets = dyn_uniform; o.dynamic_storage_offsets = dyn_storage;
    o.root_constant_ring_bytes = 1u << 20; return o;
}
d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg, d3d::DescriptorHeapType type, uint32_t n, bool vis) {
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap({type, n, vis ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None}, &heap) == d3d::Status::Ok);
    return heap;
}
GpuBindGroupLayoutEntry make_le(uint32_t b, uint32_t vis, GpuBindingLayoutType t, uint8_t bt, uint64_t min_sz = 0, uint8_t vd = 0) {
    GpuBindGroupLayoutEntry e{}; e.binding = b; e.visibility = vis; e.type = static_cast<uint8_t>(t);
    e.binding_type = bt; e.view_dimension = vd; e.min_binding_size = min_sz; return e;
}
d3d::ShaderBinding make_join(uint32_t b, d3d::DescriptorRangeType cls, uint32_t reg, bool rc = false) {
    d3d::ShaderBinding j{}; j.binding = b; j.register_class = cls; j.shader_register = reg; j.root_constants = rc; return j;
}
d3d::RootSignature make_table_rs(std::initializer_list<d3d::DescriptorRangeDesc> ranges, bool with_rc = false) {
    d3d::RootSignatureDesc rsd{}; d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable; tbl.ranges.assign(ranges.begin(), ranges.end());
    rsd.parameters.push_back(tbl);
    if (with_rc) {
        d3d::RootParameterDesc rc{}; rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.shader_register = 0; rc.num_32bit_values = 4; rsd.parameters.push_back(rc);
    }
    d3d::RootSignature rs; CHECK(d3d::RootSignature::build(rsd, &rs).ok()); return rs;
}
d3d::ViewDesc make_buf_srv(uint32_t first_elem, uint32_t num_elems, uint32_t stride) {
    d3d::ViewDesc v{}; v.dimension = d3d::ViewDimension::Buffer;
    v.first_element = first_elem; v.num_elements = num_elems; v.structure_byte_stride = stride; return v;
}
pso::D3D12GraphicsPsoDesc make_gfx_pso_desc(uint64_t vs, uint64_t ps) {
    static const pso::D3D12InputElementDesc kElems[] = {
        {"POSITION", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 0, pso::D3D12InputClassification::PerVertexData, 0},
    };
    pso::D3D12GraphicsPsoDesc d{}; d.root_signature_id = 1; d.vs = vs; d.ps = ps;
    d.pInputElementDescs = kElems; d.NumInputElements = 1; d.NumRenderTargets = 1;
    d.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM; d.DSVFormat = pso::DxgiFormat::UNKNOWN; return d;
}
class TestSlotSource final : public d3d::DescriptorSlotSource {
public:
    TestSlotSource(const bridge::StateBridgeDevice& dev, const d3d::DescriptorHeap* heap)
        : dev_(dev), heap_(heap), mem_(size_t{heap->capacity()} * heap->increment(), 0u) {}
    bool reads(const d3d::DescriptorHeap& h) const override { return &h == heap_; }
    bool snapshot(const d3d::DescriptorHeap&, uint32_t f, uint32_t c, std::vector<uint8_t>* out) const override {
        const size_t inc = heap_->increment();
        out->assign(mem_.begin() + static_cast<std::ptrdiff_t>(size_t{f} * inc),
                    mem_.begin() + static_cast<std::ptrdiff_t>(size_t{f + c} * inc));
        return true;
    }
    d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t i, d3d::DescriptorRangeType r) const override {
        d3d::ViewDescriptor v{};
        bridge::decode_view_words(dev_, reinterpret_cast<const uint32_t*>(mem_.data() + size_t{i} * heap_->increment()), r, &v);
        return v;
    }
    bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
    void write(uint32_t i, const void* w, size_t n) { std::memcpy(mem_.data() + size_t{i} * heap_->increment(), w, n); }
private:
    const bridge::StateBridgeDevice& dev_;
    const d3d::DescriptorHeap* heap_;
    std::vector<uint8_t> mem_;
};

// 1. 4-slot ReadOnlyStorage cap, table/heap priority over direct/root, writable Storage & array
//    exclusions, pre-existing dynamic Storage counted toward cap, prewarm idempotence, content_id==0.
void test_budget_cap_priority_exclusion_and_prewarm_idempotence() {
    constexpr uint32_t kVis = GpuShaderStageBits::Compute;
    auto has_dyn = [](const bridge::LayoutBinding& lb) {
        return (lb.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u;
    };

    bridge::PipelineLayoutDesc pl{};
    pl.content_id = 0x2001ull;
    pl.groups.resize(2);
    pl.groups[0].content_id = 0x1001ull;
    pl.groups[1].content_id = 0x1002ull;

    bridge::LayoutBinding pre_rw{make_le(0, kVis, GpuBindingLayoutType::Buffer, kRw), make_join(0, d3d::DescriptorRangeType::Uav, 0)};
    pre_rw.entry.flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
    pl.groups[0].bindings.push_back(pre_rw);
    pl.groups[0].bindings.push_back({make_le(1, kVis, GpuBindingLayoutType::Buffer, kRw), make_join(1, d3d::DescriptorRangeType::Uav, 1)});
    bridge::LayoutBinding arr{make_le(2, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(2, d3d::DescriptorRangeType::Srv, 0)};
    arr.entry.binding_array_size = 4;
    pl.groups[0].bindings.push_back(arr);
    pl.groups[0].bindings.push_back({make_le(3, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(3, d3d::DescriptorRangeType::Srv, 1)});
    for (uint32_t b = 4; b <= 5; ++b) {
        bridge::LayoutBinding tb{make_le(b, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(b, d3d::DescriptorRangeType::Srv, b)};
        tb.join.table_parameter = 0; tb.join.table_slot = b - 4;
        pl.groups[0].bindings.push_back(tb);
    }
    bridge::LayoutBinding hb{make_le(0, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(0, d3d::DescriptorRangeType::Srv, 10)};
    hb.join.heap = d3d::HeapAccess::Resource;
    pl.groups[1].bindings.push_back(hb);
    pl.groups[1].bindings.push_back({make_le(1, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(1, d3d::DescriptorRangeType::Srv, 11)});
    pl.groups[1].bindings.push_back({make_le(2, kVis, GpuBindingLayoutType::Buffer, kUniform), make_join(2, d3d::DescriptorRangeType::Cbv, 0)});

    std::vector<uint8_t> mod1, mod2;
    dyn::promote_layout_dynamic_buffers(pl.groups, true, true, &mod1);
    CHECK(mod1 == (std::vector<uint8_t>{1u, 1u}));
    CHECK(has_dyn(pl.groups[0].bindings[0]) && !has_dyn(pl.groups[0].bindings[1]) && !has_dyn(pl.groups[0].bindings[2]));
    CHECK(!has_dyn(pl.groups[0].bindings[3]) && has_dyn(pl.groups[0].bindings[4]) && has_dyn(pl.groups[0].bindings[5]));
    CHECK(has_dyn(pl.groups[1].bindings[0]) && !has_dyn(pl.groups[1].bindings[1]) && has_dyn(pl.groups[1].bindings[2]));

    // Prewarm round-trip idempotence.
    std::vector<uint8_t> before;
    for (const auto& g : pl.groups) for (const auto& lb : g.bindings) before.push_back(lb.entry.flags);
    dyn::promote_layout_dynamic_buffers(pl.groups, true, true, &mod2);
    CHECK(mod2 == (std::vector<uint8_t>{0u, 0u}));
    size_t fi = 0;
    for (const auto& g : pl.groups) for (const auto& lb : g.bindings) CHECK(lb.entry.flags == before[fi++]);

    // 2 table + 3 direct -> 2 table + first 2 direct promoted (cap 4), 3rd direct static.
    bridge::PipelineLayoutDesc pl2{}; pl2.groups.resize(1);
    for (uint32_t b = 0; b < 3; ++b)
        pl2.groups[0].bindings.push_back({make_le(b, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(b, d3d::DescriptorRangeType::Srv, b)});
    for (uint32_t b = 3; b < 5; ++b) {
        bridge::LayoutBinding tb{make_le(b, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(b, d3d::DescriptorRangeType::Srv, b)};
        tb.join.table_parameter = 0; tb.join.table_slot = b - 3;
        pl2.groups[0].bindings.push_back(tb);
    }
    dyn::promote_layout_dynamic_buffers(pl2.groups, true, true, &mod1);
    CHECK(has_dyn(pl2.groups[0].bindings[0]) && has_dyn(pl2.groups[0].bindings[1]) && !has_dyn(pl2.groups[0].bindings[2]));
    CHECK(has_dyn(pl2.groups[0].bindings[3]) && has_dyn(pl2.groups[0].bindings[4]));

    // Modified group clears CreateBindGroupLayout::content_id while keeping CreatePipelineLayout::content_id.
    d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(1000), &states);
    dev.register_buffer(300, 0x400000ull, 4096); dev.register_shader_module(0x5A01ull, 10);
    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
    const d3d::ViewDesc srv = make_buf_srv(64, 64, 4);
    CHECK(heaps.create_shader_resource_view(300, &srv, heap->cpu_handle(0)) == d3d::Status::Ok);
    d3d::RootSignature rs = make_table_rs({{d3d::DescriptorRangeType::Srv, 1, 0, 0, 0}});
    bridge::PipelineLayoutDesc cs_pl{}; cs_pl.content_id = 0x7777ull;
    bridge::GroupLayoutDesc cs_g{}; cs_g.content_id = 0x6666ull;
    cs_g.bindings.push_back({make_le(0, kVis, GpuBindingLayoutType::Buffer, kRo), make_join(0, d3d::DescriptorRangeType::Srv, 0)});
    cs_pl.groups.push_back(cs_g);
    dev.register_pipeline_layout(0x5A01ull, 0, cs_pl);
    auto cpso = dev.create_compute_pipeline_state({1, 0x5A01ull}, &rs);
    CHECK(cpso != nullptr);
    gpu::CommandEncoder enc; bridge::CommandListBridge cl(dev, enc);
    d3d::DescriptorHeap* vis[] = {heap};
    CHECK(cl.SetDescriptorHeaps(1, vis) == d3d::Status::Ok && cl.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    cl.SetComputePipelineState(cpso.get());
    CHECK(cl.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    cl.Dispatch(1, 1, 1); cl.Close();
    bool saw_bgl = false, saw_pl = false;
    for (const Packet& p : decode(enc)) {
        if (p.opcode == GpuOpcode::CreateBindGroupLayout) {
            const auto bgl = pod<GpuCreateBindGroupLayoutPayload>(p);
            const auto e0 = pod<GpuBindGroupLayoutEntry>(p, sizeof(bgl));
            CHECK(bgl.content_id == 0u && (e0.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u);
            saw_bgl = true;
        } else if (p.opcode == GpuOpcode::CreatePipelineLayout) {
            CHECK(pod<GpuCreatePipelineLayoutPayload>(p).content_id == 0x7777ull);
            saw_pl = true;
        }
    }
    CHECK(saw_bgl && saw_pl);
}

// 2. 100 draws advancing a table ReadOnlyStorage buffer at 256B steps -> 1 CreateBindGroup2, 100 SetBindGroup2.
void test_100_draws_table_ro_storage_share_one_bind_group() {
    d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(2000), &states);
    constexpr uint32_t kRt = 100, kVb = 200, kBuf = 300;
    constexpr uint64_t kVs = 0xA201ull, kPs = 0xA202ull;
    dev.register_texture(kRt, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_buffer(kBuf, 0x500000ull, 131072);
    dev.register_shader_module(kVs, 1); dev.register_shader_module(kPs, 2);

    d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 1, false);
    d3d::DescriptorHeap* srv_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 100, true);
    CHECK(heaps.create_render_target_view(kRt, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
    for (uint32_t i = 0; i < 100u; ++i) {
        const d3d::ViewDesc srv = make_buf_srv(i * 64u, 64u, 4u);
        CHECK(heaps.create_shader_resource_view(kBuf, &srv, srv_heap->cpu_handle(i)) == d3d::Status::Ok);
    }
    d3d::RootSignature rs = make_table_rs({{d3d::DescriptorRangeType::Srv, 1, 0, 0, 0}});
    bridge::PipelineLayoutDesc pl{}; bridge::GroupLayoutDesc g{};
    g.bindings.push_back({make_le(0, GpuShaderStageBits::Vertex, GpuBindingLayoutType::Buffer, kRo),
                          make_join(0, d3d::DescriptorRangeType::Srv, 0)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kVs, kPs, pl);
    auto gpso = dev.create_graphics_pipeline_state(make_gfx_pso_desc(kVs, kPs), &rs);
    CHECK(gpso != nullptr);

    gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
    d3d::DescriptorHeap* vis[] = {srv_heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok && list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const gpu::d3d12_xs::D3D12VertexBufferView vb{kVb, 0, 36, 12};
    list.IASetVertexBuffers(0, 1, &vb);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);
    for (uint32_t i = 0; i < 100u; ++i) {
        CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(i)) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
    }
    list.DrawInstanced(3, 1, 0, 0);  // 101st identical draw -> SetBindGroup2 elided
    list.Close();

    const auto pkts = decode(enc);
    const auto creates = collect_creates(pkts);
    const auto sets = collect_sets(pkts);
    CHECK(creates.size() == 1u && creates[0].entries.size() == 1u);
    CHECK(creates[0].entries[0].resource_id == kBuf && creates[0].entries[0].offset == 0u && creates[0].entries[0].size == 256u);
    CHECK(sets.size() == 100u);
    for (uint32_t i = 0; i < 100u && i < sets.size(); ++i) {
        CHECK(sets[i].bind_group_id == creates[0].id && sets[i].dyn_offsets == (std::vector<uint32_t>{i * 256u}));
    }
    CHECK(list.stats().bind_groups_created == 1u && list.stats().bind_groups_shared == 99u);
}

// 3. Safety guards: kWholeSize root SRV stays dyn_off==0; size < min_binding_size, non-4B size,
//    unaligned offset, OOB, and >4 GiB do NOT lift.
void test_ro_storage_lift_safety_guards() {
    {
        d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
        bridge::StateBridgeDevice dev(heaps, make_options(3000), &states);
        constexpr uint64_t kCs = 0xB201ull, kVa = 0x600000ull;
        dev.register_buffer(300, kVa, 4096); dev.register_shader_module(kCs, 1);
        d3d::RootSignatureDesc rsd{}; d3d::RootParameterDesc rp{};
        rp.parameter_type = d3d::RootParameterType::Srv; rsd.parameters.push_back(rp);
        d3d::RootSignature rs; CHECK(d3d::RootSignature::build(rsd, &rs).ok());
        bridge::PipelineLayoutDesc pl{}; bridge::GroupLayoutDesc g{};
        g.bindings.push_back({make_le(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kRo),
                              make_join(0, d3d::DescriptorRangeType::Srv, 0)});
        pl.groups.push_back(g); dev.register_pipeline_layout(kCs, 0, pl);
        auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs); CHECK(cpso != nullptr);
        gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootShaderResourceView(0, kVa + 512u) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1); list.Close();
        const auto pkts = decode(enc);
        const auto creates = collect_creates(pkts); const auto sets = collect_sets(pkts);
        CHECK(creates.size() == 1u && creates[0].entries[0].offset == 512u && creates[0].entries[0].size == 0u);
        CHECK(sets.size() == 1u && sets[0].dyn_offsets == (std::vector<uint32_t>{0u}));
    }

    GpuBindGroupLayoutEntry le = make_le(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kRo, 128u);
    le.flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
    d3d::BindGroupEntry ce{}; ce.kind = d3d::BindResourceKind::Buffer; ce.resource_id = 42;
    dyn::PendingState st{};
    auto run = [&](uint64_t off, uint64_t sz, uint64_t alloc, GpuBindGroupEntry2* out_e) {
        *out_e = GpuBindGroupEntry2{};
        out_e->resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        out_e->resource_id = 42; out_e->offset = off; out_e->size = sz;
        dyn::lift_dynamic_buffer_offsets(
            std::span<const GpuBindGroupLayoutEntry>(&le, 1u), std::span<const d3d::BindGroupEntry>(&ce, 1u),
            std::span<GpuBindGroupEntry2>(out_e, 1u), {}, [alloc](uint32_t) -> uint64_t { return alloc; }, &st);
    };
    GpuBindGroupEntry2 e{};
    run(512u, 0u, 4096u, &e);            CHECK(e.offset == 512u && st.offsets == (std::vector<uint32_t>{0u}));          // kWholeSize
    run(512u, 64u, 4096u, &e);           CHECK(e.offset == 512u && st.offsets == (std::vector<uint32_t>{0u}));          // < min_binding_size
    run(512u, 130u, 4096u, &e);          CHECK(e.offset == 512u && st.offsets == (std::vector<uint32_t>{0u}));          // non-4B size
    run(0x40u, 128u, 4096u, &e);         CHECK(e.offset == 0x40u && st.offsets == (std::vector<uint32_t>{0u}));         // unaligned off
    run(0x100000100ull, 256u, 0x200000000ull, &e); CHECK(e.offset == 0x100000100ull && st.offsets == (std::vector<uint32_t>{0u}));  // >4 GiB
    run(3840u, 512u, 4096u, &e);         CHECK(e.offset == 3840u && st.offsets == (std::vector<uint32_t>{0u}));         // OOB
    run(512u, 128u, 4096u, &e);          CHECK(e.offset == 0u && st.offsets == (std::vector<uint32_t>{512u}));          // exact valid
}

// 4. Mixed 8 Uniform + 4 ReadOnlyStorage = 12 inline dynamic offsets in ascending binding order.
void test_mixed_8_uniform_plus_4_ro_storage_12_inline_offsets() {
    d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(4000), &states);
    constexpr uint32_t kCb = 301, kSrv = 302;
    constexpr uint64_t kCs = 0xC201ull, kCbVa = 0x700000ull;
    dev.register_buffer(kCb, kCbVa, 131072); dev.register_buffer(kSrv, 0x800000ull, 131072);
    dev.register_shader_module(kCs, 1);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 24, true);
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t base = pass * 12u;
        for (uint32_t i = 0; i < 8u; ++i) {
            const d3d::ConstantBufferViewDesc cv{kCbVa + uint64_t{pass * 8u + i + 1u} * 256u, 256u};
            CHECK(heaps.create_constant_buffer_view(&cv, heap->cpu_handle(base + i)) == d3d::Status::Ok);
        }
        for (uint32_t j = 0; j < 4u; ++j) {
            const d3d::ViewDesc sv = make_buf_srv((pass * 4u + j + 1u) * 64u, 64u, 4u);
            CHECK(heaps.create_shader_resource_view(kSrv, &sv, heap->cpu_handle(base + 8u + j)) == d3d::Status::Ok);
        }
    }
    d3d::RootSignature rs = make_table_rs({{d3d::DescriptorRangeType::Cbv, 8, 0, 0, 0},
                                           {d3d::DescriptorRangeType::Srv, 4, 0, 0, 8}});
    bridge::PipelineLayoutDesc pl{}; bridge::GroupLayoutDesc g{};
    for (uint32_t j = 4; j-- > 0;)
        g.bindings.push_back({make_le(8u + j, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kRo),
                              make_join(8u + j, d3d::DescriptorRangeType::Srv, j)});
    for (uint32_t i = 8; i-- > 0;)
        g.bindings.push_back({make_le(i, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform, 256u),
                              make_join(i, d3d::DescriptorRangeType::Cbv, i)});
    pl.groups.push_back(g); dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs); CHECK(cpso != nullptr);

    gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
    d3d::DescriptorHeap* vis[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok && list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok); list.Dispatch(1, 1, 1);
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(12)) == d3d::Status::Ok); list.Dispatch(1, 1, 1);
    list.Close();

    const auto pkts = decode(enc);
    const auto creates = collect_creates(pkts); const auto sets = collect_sets(pkts);
    CHECK(creates.size() == 1u && creates[0].entries.size() == 12u);
    for (uint32_t k = 0; k < 12u; ++k) CHECK(creates[0].entries[k].binding == k && creates[0].entries[k].offset == 0u);
    CHECK(sets.size() == 2u && sets[0].bind_group_id == creates[0].id && sets[1].bind_group_id == creates[0].id);
    CHECK(sets[0].dyn_offsets.size() == 12u && sets[1].dyn_offsets.size() == 12u);
    for (uint32_t i = 0; i < 8u; ++i) {
        CHECK(sets[0].dyn_offsets[i] == (i + 1u) * 256u && sets[1].dyn_offsets[i] == (8u + i + 1u) * 256u);
    }
    for (uint32_t j = 0; j < 4u; ++j) {
        CHECK(sets[0].dyn_offsets[8u + j] == (j + 1u) * 256u && sets[1].dyn_offsets[8u + j] == (4u + j + 1u) * 256u);
    }
    CHECK(list.stats().bind_groups_created == 1u && list.stats().bind_groups_shared == 1u);
}

// 5. refresh_memory_bind_groups in-place dynamic-offset patching for memory-backed ReadOnlyStorage.
void test_refresh_memory_bind_groups_ro_storage_in_place_patch() {
    d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
    struct Holder { std::unique_ptr<TestSlotSource> src; } holder;
    struct Forward final : d3d::DescriptorSlotSource {
        Holder* h = nullptr;
        bool reads(const d3d::DescriptorHeap& x) const override { return h->src && h->src->reads(x); }
        bool snapshot(const d3d::DescriptorHeap& x, uint32_t f, uint32_t c, std::vector<uint8_t>* o) const override { return h->src->snapshot(x, f, c, o); }
        d3d::ViewDescriptor view(const d3d::DescriptorHeap& x, uint32_t i, d3d::DescriptorRangeType r) const override { return h->src->view(x, i, r); }
        bool sampler(const d3d::DescriptorHeap& x, uint32_t i, d3d::SamplerDesc* o) const override { return h->src->sampler(x, i, o); }
    } forward;
    forward.h = &holder;

    bridge::BridgeOptions opts = make_options(5000); opts.slot_source = &forward;
    bridge::StateBridgeDevice dev(heaps, opts, &states);
    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 8, true);
    holder.src = std::make_unique<TestSlotSource>(dev, heap);

    constexpr uint32_t kBuf = 300, kTex1 = 401, kTex2 = 402;
    constexpr uint64_t kCs = 0xE201ull;
    dev.register_buffer(kBuf, 0x500000ull, 8192);
    bridge::TextureInfo t1{pso::DxgiFormat::R8G8B8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    t1.gpu_va = 0x7E00'0001'0000ull;
    bridge::TextureInfo t2 = t1; t2.gpu_va = 0x7E00'0002'0000ull;
    dev.register_texture(kTex1, t1); dev.register_texture(kTex2, t2);
    dev.register_shader_module(kCs, 1);

    auto write_buf_srv = [&](uint32_t byte_off) {
        d3d::ViewDescriptor v{}; v.kind = d3d::DescriptorKind::Srv; v.resource_id = kBuf;
        v.dimension = d3d::ViewDimension::Buffer; v.first_element_or_address = byte_off / 4u;
        v.num_elements_or_size = 64u; v.structure_byte_stride = 4u;
        uint32_t w[8] = {}; CHECK(bridge::view_words(dev, v, w) == bridge::WordsStatus::Ok);
        holder.src->write(0, w, sizeof(w));
    };
    auto write_tex = [&](uint32_t tid) {
        d3d::ViewDescriptor v{}; v.kind = d3d::DescriptorKind::Srv; v.resource_id = tid;
        v.format = 28; v.dimension = d3d::ViewDimension::Texture2D; v.mip_levels = 1;
        uint32_t w[8] = {}; CHECK(bridge::view_words(dev, v, w) == bridge::WordsStatus::Ok);
        holder.src->write(1, w, sizeof(w));
    };
    write_buf_srv(0x200u); write_tex(kTex1);

    d3d::RootSignature rs = make_table_rs({{d3d::DescriptorRangeType::Srv, 2, 0, 0, 0}}, /*with_rc=*/true);
    bridge::PipelineLayoutDesc pl{}; bridge::GroupLayoutDesc g{};
    g.bindings.push_back({make_le(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kRo), make_join(0, d3d::DescriptorRangeType::Srv, 0)});
    g.bindings.push_back({make_le(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform), make_join(1, d3d::DescriptorRangeType::Cbv, 0, true)});
    g.bindings.push_back({make_le(2, GpuShaderStageBits::Compute, GpuBindingLayoutType::Texture, static_cast<uint8_t>(GpuTextureSampleType::Float), 0, static_cast<uint8_t>(GpuTextureViewDimension::Dim2D)),
                          make_join(2, d3d::DescriptorRangeType::Srv, 1)});
    pl.groups.push_back(g); dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs); CHECK(cpso != nullptr);

    gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
    d3d::DescriptorHeap* vis[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok && list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    const uint32_t rc_vals[4] = {1u, 2u, 3u, 4u};
    CHECK(list.SetComputeRoot32BitConstants(1, 4, rc_vals, 0) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1); list.Close();

    const auto s0 = collect_sets(decode(enc));
    CHECK(s0.size() == 1u && s0[0].dyn_offsets.size() == 2u && s0[0].dyn_offsets[0] == 0x200u);
    const uint32_t bg1 = s0[0].bind_group_id, rc_off = s0[0].dyn_offsets[1];

    // Mutate ONLY ReadOnlyStorage offset -> 0 new CreateBindGroup2, in-place patch!
    write_buf_srv(0x600u);
    gpu::CommandEncoder prelude1;
    CHECK(list.refresh_memory_bind_groups(prelude1) == 1u && prelude1.size() == 0u);
    list.mark_submitted();
    CHECK(list.stats().bind_groups_refresh_dyn_patched == 1u && list.stats().bind_groups_refresh_created == 0u);
    const auto s1 = collect_sets(decode(enc));
    CHECK(s1.size() == 1u && s1[0].bind_group_id == bg1 && s1[0].dyn_offsets[0] == 0x600u && s1[0].dyn_offsets[1] == rc_off);

    // Mutate BOTH texture and storage offset -> rebuilds static entry and patches dynamic offset.
    write_buf_srv(0xA00u); write_tex(kTex2);
    gpu::CommandEncoder prelude2;
    CHECK(list.refresh_memory_bind_groups(prelude2) == 1u);
    list.mark_submitted();
    CHECK(list.stats().bind_groups_refresh_dyn_patched == 1u);
    const auto c2 = collect_creates(decode(enc)); const auto s2 = collect_sets(decode(enc));
    CHECK(c2.size() == 1u && c2[0].entries[0].offset == 0u && c2[0].entries[2].resource_id == kTex2);
    CHECK(s2.size() == 1u && s2[0].dyn_offsets[0] == 0xA00u && s2[0].dyn_offsets[1] == rc_off);
}

// 6. Relocated ReadOnlyStorage (va != 0) lifts & warm-pools; writable pool-home (va == 0) stays static.
void test_relocated_ro_storage_lifts_and_warm_pools_vs_writable_pool_home() {
    d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
    constexpr uint32_t kBuf = 300, kChunk = 777;
    constexpr uint64_t kCs = 0xF201ull;
    uint32_t reloc_calls = 0;
    std::unordered_map<uint32_t, std::vector<Packet>> deferred;

    bridge::BridgeOptions opts = make_options(6000);
    opts.defer_device_object = [&](uint32_t id, gpu::CommandEncoder& ce) { deferred[id] = decode(ce); };
    opts.relocate_storage = [&](uint64_t, uint64_t, uint32_t* id, uint64_t* off) {
        *id = kChunk; *off = uint64_t{reloc_calls++} * 256u; return true;
    };
    bridge::StateBridgeDevice dev(heaps, opts, &states);
    dev.register_buffer(kBuf, 0x600000ull, 4096); dev.register_buffer(kChunk, 0x900000ull, 1u << 20);
    dev.register_shader_module(kCs, 1);

    d3d::DescriptorHeap* srv_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    for (uint32_t i = 0; i < 4u; ++i) {
        const d3d::ViewDesc srv = make_buf_srv(1u + i * 2u, 8u, 16u);  // unaligned 0x10..0x70, size 128
        CHECK(heaps.create_shader_resource_view(kBuf, &srv, srv_heap->cpu_handle(i)) == d3d::Status::Ok);
    }
    d3d::RootSignature rs = make_table_rs({{d3d::DescriptorRangeType::Srv, 1, 0, 0, 0}});
    bridge::PipelineLayoutDesc pl{}; bridge::GroupLayoutDesc g{};
    g.bindings.push_back({make_le(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kRo), make_join(0, d3d::DescriptorRangeType::Srv, 0)});
    pl.groups.push_back(g); dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs); CHECK(cpso != nullptr);

    {
        gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
        d3d::DescriptorHeap* vis[] = {srv_heap};
        CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok && list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        for (uint32_t i = 0; i < 4u; ++i) {
            CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(i)) == d3d::Status::Ok);
            list.Dispatch(1, 1, 1);
        }
        list.Close();
        CHECK(list.stats().bind_groups_created == 1u && list.stats().bind_groups_shared == 3u);
        const auto sets = collect_sets(decode(enc));
        CHECK(sets.size() == 4u);
        for (uint32_t i = 0; i < 4u && i < sets.size(); ++i)
            CHECK(sets[i].bind_group_id == sets[0].bind_group_id && sets[i].dyn_offsets == (std::vector<uint32_t>{i * 256u}));
        const auto bg_creates = collect_creates(deferred[sets[0].bind_group_id]);
        CHECK(bg_creates.size() == 1u && bg_creates[0].entries[0].resource_id == kChunk &&
              bg_creates[0].entries[0].offset == 0u && bg_creates[0].entries[0].size == 128u);
    }
    CHECK(dev.warm_shared_bind_group_count() == 1u);

    // Direct check: writable pool-home (va==0) -> has_static_relocation==true; RO storage (va!=0) -> false.
    GpuBindGroupLayoutEntry le = make_le(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kRw);
    le.flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
    d3d::BindGroupEntry ce{}; ce.kind = d3d::BindResourceKind::Buffer; ce.resource_id = 900;
    GpuBindGroupEntry2 ge{}; ge.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    ge.resource_id = 900; ge.offset = 256u; ge.size = 128u;
    d3d::CachedBindGroup::Relocation pool_r{0u, true, 0ull, 128u, 128u, 900u, 256u};
    dyn::PendingState st{};
    dyn::lift_dynamic_buffer_offsets(
        std::span<const GpuBindGroupLayoutEntry>(&le, 1u), std::span<const d3d::BindGroupEntry>(&ce, 1u),
        std::span<GpuBindGroupEntry2>(&ge, 1u), std::span<const d3d::CachedBindGroup::Relocation>(&pool_r, 1u),
        [](uint32_t) -> uint64_t { return 4096u; }, &st);
    CHECK(st.has_static_relocation == true);

    le.binding_type = kRo; ge.offset = 512u;
    d3d::CachedBindGroup::Relocation ro_r{0u, true, 0x600040ull, 128u, 0u, 900u, 512u};
    dyn::lift_dynamic_buffer_offsets(
        std::span<const GpuBindGroupLayoutEntry>(&le, 1u), std::span<const d3d::BindGroupEntry>(&ce, 1u),
        std::span<GpuBindGroupEntry2>(&ge, 1u), std::span<const d3d::CachedBindGroup::Relocation>(&ro_r, 1u),
        [](uint32_t) -> uint64_t { return 4096u; }, &st);
    CHECK(ge.offset == 0u && st.offsets == (std::vector<uint32_t>{512u}) && st.has_static_relocation == false);
}

// 7. Lock-free prepare_compute_dispatch claim fast-path & device-recovery re-claim.
void test_lock_free_compute_claim_fast_path_and_recovery() {
    namespace ep = playgta6::gpu::eager_pso;
    ep::reset_stats(); ep::configure({false, nullptr, ep::kDefaultMaxOutstanding});

    d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(7000), &states);
    dev.register_shader_module(0x7A01ull, 11); dev.register_shader_module(0x7A02ull, 12);
    d3d::RootSignature rs; CHECK(d3d::RootSignature::build({}, &rs).ok());

    auto cpso1 = dev.create_compute_pipeline_state({1, 0x7A01ull}, &rs); CHECK(cpso1 != nullptr);
    for (int cl_i = 0; cl_i < 2; ++cl_i) {
        gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso1.get());
        for (int i = 0; i < 5; ++i) list.Dispatch(1, 1, 1);
        list.Close();
        const uint32_t expect = (cl_i == 0) ? 1u : 0u;
        CHECK(list.stats().pipelines_created == expect && count_op(decode(enc), GpuOpcode::CreateComputePipeline2) == expect);
    }

    ep::reset_stats(); ep::configure({true, nullptr, ep::kDefaultMaxOutstanding});
    auto cpso2 = dev.create_compute_pipeline_state({1, 0x7A02ull}, &rs); CHECK(cpso2 != nullptr);
    uint32_t eager_submits = 0;
    dev.emit_eager_pipeline(*cpso2, [&](gpu::CommandEncoder& e) { eager_submits += count_op(decode(e), GpuOpcode::CreateComputePipeline2); });
    CHECK(eager_submits == 1u);

    // Recovery before first dispatch -> slow path fires claim_rerequest once, then lock-free fast path.
    ep::note_device_recovered();
    {
        gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso2.get());
        list.Dispatch(1, 1, 1); list.Dispatch(1, 1, 1); list.Close();
        CHECK(list.stats().pipelines_created == 1u && count_op(decode(enc), GpuOpcode::CreateComputePipeline2) == 1u);
        CHECK(ep::stats().rerequested == 1u);
    }
    // Recovery after first dispatch -> re-checks cleanly once without duplicating CreateComputePipeline2.
    ep::note_device_recovered();
    {
        gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso2.get());
        list.Dispatch(1, 1, 1); list.Dispatch(1, 1, 1); list.Close();
        CHECK(list.stats().pipelines_created == 0u && count_op(decode(enc), GpuOpcode::CreateComputePipeline2) == 0u);
    }
    ep::configure({false, nullptr, ep::kDefaultMaxOutstanding}); ep::reset_stats();
}

// 8. BridgeOptions::dynamic_storage_offsets defaults to false (#3379) and disables storage promotion while keeping CBVs dynamic.
void test_disable_dynamic_storage_offsets_keeps_cbv_dynamic() {
    CHECK(!bridge::BridgeOptions{}.dynamic_storage_offsets);
    CHECK(bridge::BridgeOptions{}.dynamic_uniform_offsets);
    d3d::DescriptorHeapRegistry heaps; d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(8000, /*dyn_uniform=*/true, /*dyn_storage=*/false), &states);
    constexpr uint32_t kCb = 301, kSrv = 302;
    constexpr uint64_t kCs = 0x8A01ull, kCbVa = 0x500000ull;
    dev.register_buffer(kCb, kCbVa, 4096); dev.register_buffer(kSrv, 0x600000ull, 4096);
    dev.register_shader_module(kCs, 1);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
    const d3d::ConstantBufferViewDesc cv{kCbVa + 0x100u, 256u};
    const d3d::ViewDesc sv = make_buf_srv(128u, 64u, 4u);  // offset 0x200, size 256
    CHECK(heaps.create_constant_buffer_view(&cv, heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kSrv, &sv, heap->cpu_handle(1)) == d3d::Status::Ok);

    d3d::RootSignature rs = make_table_rs({{d3d::DescriptorRangeType::Cbv, 1, 0, 0, 0},
                                           {d3d::DescriptorRangeType::Srv, 1, 0, 0, 1}});
    bridge::PipelineLayoutDesc pl{}; bridge::GroupLayoutDesc g{};
    g.bindings.push_back({make_le(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform, 256u), make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    g.bindings.push_back({make_le(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kRo), make_join(1, d3d::DescriptorRangeType::Srv, 0)});
    pl.groups.push_back(g); dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs); CHECK(cpso != nullptr);

    gpu::CommandEncoder enc; bridge::CommandListBridge list(dev, enc);
    d3d::DescriptorHeap* vis[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok && list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1); list.Close();

    const auto pkts = decode(enc);
    bool saw_bgl = false;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::CreateBindGroupLayout) {
            const auto bgl = pod<GpuCreateBindGroupLayoutPayload>(p);
            const auto e0 = pod<GpuBindGroupLayoutEntry>(p, sizeof(bgl));
            const auto e1 = pod<GpuBindGroupLayoutEntry>(p, sizeof(bgl) + sizeof(GpuBindGroupLayoutEntry));
            CHECK(bgl.entry_count == 2u && (e0.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u &&
                  (e1.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u);
            saw_bgl = true;
        }
    }
    CHECK(saw_bgl);
    const auto creates = collect_creates(pkts); const auto sets = collect_sets(pkts);
    CHECK(creates.size() == 1u && creates[0].entries.size() == 2u);
    CHECK(creates[0].entries[0].resource_id == kCb && creates[0].entries[0].offset == 0u);
    CHECK(creates[0].entries[1].resource_id == kSrv && creates[0].entries[1].offset == 0x200u);
    CHECK(sets.size() == 1u && sets[0].dyn_offsets == (std::vector<uint32_t>{0x100u}));
}

}  // namespace

int main() {
    test_budget_cap_priority_exclusion_and_prewarm_idempotence();
    test_100_draws_table_ro_storage_share_one_bind_group();
    test_ro_storage_lift_safety_guards();
    test_mixed_8_uniform_plus_4_ro_storage_12_inline_offsets();
    test_refresh_memory_bind_groups_ro_storage_in_place_patch();
    test_relocated_ro_storage_lifts_and_warm_pools_vs_writable_pool_home();
    test_lock_free_compute_claim_fast_path_and_recovery();
    test_disable_dynamic_storage_offsets_keeps_cbv_dynamic();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_dynamic_storage_offsets: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dynamic_storage_offsets: OK\n");
    return 0;
}
