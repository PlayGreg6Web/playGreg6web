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
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_dynamic_cbv_offsets.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace dyn_cbv = playgta6::gpu::dynamic_cbv;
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
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(enc.data() + off, enc.data() + off + h.payload_bytes);
        off += h.payload_bytes;
        out.push_back(std::move(p));
    }
    CHECK(off == enc.size());
    return out;
}

template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    T v{};
    CHECK(p.payload.size() >= offset + sizeof(T));
    if (p.payload.size() >= offset + sizeof(T)) {
        std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    }
    return v;
}

struct DecodedSetBindGroup {
    uint32_t group_index = 0;
    uint32_t bind_group_id = 0;
    std::vector<uint32_t> dyn_offsets;
};

std::vector<DecodedSetBindGroup> collect_set_bind_groups(const std::vector<Packet>& pkts) {
    std::vector<DecodedSetBindGroup> out;
    for (const Packet& p : pkts) {
        if (p.opcode != GpuOpcode::SetBindGroup2) {
            continue;
        }
        const auto hdr = pod<GpuSetBindGroup2Payload>(p);
        DecodedSetBindGroup s;
        s.group_index = hdr.group_index;
        s.bind_group_id = hdr.bind_group_id;
        s.dyn_offsets.resize(hdr.dynamic_offset_count);
        for (uint32_t i = 0; i < hdr.dynamic_offset_count; ++i) {
            s.dyn_offsets[i] = pod<uint32_t>(p, sizeof(hdr) + size_t{i} * sizeof(uint32_t));
        }
        out.push_back(std::move(s));
    }
    return out;
}

struct DecodedCreateBindGroup {
    uint32_t id = 0;
    uint32_t layout_id = 0;
    std::vector<GpuBindGroupEntry2> entries;
};

std::vector<DecodedCreateBindGroup> collect_create_bind_groups(const std::vector<Packet>& pkts) {
    std::vector<DecodedCreateBindGroup> out;
    for (const Packet& p : pkts) {
        if (p.opcode != GpuOpcode::CreateBindGroup2) {
            continue;
        }
        const auto hdr = pod<GpuCreateBindGroup2Payload>(p);
        DecodedCreateBindGroup g;
        g.id = hdr.id;
        g.layout_id = hdr.layout_id;
        g.entries.resize(hdr.entry_count);
        for (uint32_t i = 0; i < hdr.entry_count; ++i) {
            g.entries[i] = pod<GpuBindGroupEntry2>(p, sizeof(hdr) + size_t{i} * sizeof(GpuBindGroupEntry2));
        }
        out.push_back(std::move(g));
    }
    return out;
}

bridge::BridgeOptions make_options(uint32_t first_id, bool dynamic_uniform_offsets = true) {
    bridge::BridgeOptions o;
    auto next = std::make_shared<std::atomic<uint32_t>>(first_id);
    o.id_allocator = [next] { return next->fetch_add(1u); };
    o.share_bind_groups = true;
    o.dynamic_uniform_offsets = dynamic_uniform_offsets;
    o.root_constant_ring_bytes = 1u << 20;
    return o;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg, d3d::DescriptorHeapType type, uint32_t n,
                               bool visible) {
    d3d::DescriptorHeapDesc desc{};
    desc.type = type;
    desc.num_descriptors = n;
    desc.flags = visible ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok);
    return heap;
}

GpuBindGroupLayoutEntry make_layout_entry(uint32_t binding, uint32_t vis, GpuBindingLayoutType type,
                                          uint8_t binding_type, uint64_t min_size = 0, uint8_t view_dim = 0) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = vis;
    e.type = static_cast<uint8_t>(type);
    e.binding_type = binding_type;
    e.view_dimension = view_dim;
    e.min_binding_size = min_size;
    return e;
}

d3d::ShaderBinding make_join(uint32_t binding, d3d::DescriptorRangeType cls, uint32_t reg,
                             bool root_constants = false) {
    d3d::ShaderBinding b{};
    b.binding = binding;
    b.register_class = cls;
    b.shader_register = reg;
    b.root_constants = root_constants;
    return b;
}

pso::D3D12GraphicsPsoDesc make_gfx_pso_desc(uint64_t vs, uint64_t ps) {
    static const pso::D3D12InputElementDesc kElems[] = {
        {"POSITION", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 0, pso::D3D12InputClassification::PerVertexData, 0},
    };
    pso::D3D12GraphicsPsoDesc d{};
    d.root_signature_id = 1;
    d.vs = vs;
    d.ps = ps;
    d.pInputElementDescs = kElems;
    d.NumInputElements = 1;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    d.DSVFormat = pso::DxgiFormat::UNKNOWN;
    return d;
}

class TestSlotSource final : public d3d::DescriptorSlotSource {
public:
    TestSlotSource(const bridge::StateBridgeDevice& device, const d3d::DescriptorHeap* heap)
        : device_(device), heap_(heap), memory_(size_t{heap->capacity()} * heap->increment(), 0u) {}
    bool reads(const d3d::DescriptorHeap& heap) const override { return &heap == heap_; }
    bool snapshot(const d3d::DescriptorHeap&, uint32_t first, uint32_t count,
                  std::vector<uint8_t>* out) const override {
        const size_t inc = heap_->increment();
        out->assign(memory_.begin() + static_cast<std::ptrdiff_t>(size_t{first} * inc),
                    memory_.begin() + static_cast<std::ptrdiff_t>(size_t{first + count} * inc));
        return true;
    }
    d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t index,
                             d3d::DescriptorRangeType range) const override {
        d3d::ViewDescriptor v{};
        bridge::decode_view_words(device_, words(index), range, &v);
        return v;
    }
    bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
    void write(uint32_t index, const void* w, size_t bytes) {
        std::memcpy(memory_.data() + size_t{index} * heap_->increment(), w, bytes);
    }
    const uint32_t* words(uint32_t index) const {
        return reinterpret_cast<const uint32_t*>(memory_.data() + size_t{index} * heap_->increment());
    }

private:
    const bridge::StateBridgeDevice& device_;
    const d3d::DescriptorHeap* heap_;
    std::vector<uint8_t> memory_;
};

// ------------------------------------------------------------------------------------------------
// Test 1: Cross-group budget cap (8 total), priority (root constants -> direct CBVs -> table CBVs),
//         binding-array exclusion, prewarm round-trip idempotence, and header.content_id == 0.
// ------------------------------------------------------------------------------------------------
void test_budget_cap_priority_and_prewarm_idempotence() {
    bridge::PipelineLayoutDesc pl{};
    pl.content_id = 0x2001ull;
    pl.groups.resize(2);
    pl.groups[0].content_id = 0x1001ull;
    pl.groups[1].content_id = 0x1002ull;

    constexpr uint32_t kVis = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
    constexpr uint8_t kUniform = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    constexpr uint8_t kRoStorage = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);

    // Group 0: b0 root constants, b1 binding-array uniform (ineligible), b2..b4 direct CBVs, b5..b7 table CBVs.
    pl.groups[0].bindings.push_back(
        {make_layout_entry(0, kVis, GpuBindingLayoutType::Buffer, kUniform), make_join(0, d3d::DescriptorRangeType::Cbv, 0, true)});
    {
        bridge::LayoutBinding arr{};
        arr.entry = make_layout_entry(1, kVis, GpuBindingLayoutType::Buffer, kUniform);
        arr.entry.binding_array_size = 4;
        arr.join = make_join(1, d3d::DescriptorRangeType::Cbv, 1);
        pl.groups[0].bindings.push_back(arr);
    }
    for (uint32_t b = 2; b <= 4; ++b) {
        pl.groups[0].bindings.push_back(
            {make_layout_entry(b, kVis, GpuBindingLayoutType::Buffer, kUniform), make_join(b, d3d::DescriptorRangeType::Cbv, b)});
    }
    for (uint32_t b = 5; b <= 7; ++b) {
        bridge::LayoutBinding tb{};
        tb.entry = make_layout_entry(b, kVis, GpuBindingLayoutType::Buffer, kUniform);
        tb.join = make_join(b, d3d::DescriptorRangeType::Cbv, b);
        tb.join.table_parameter = 0;
        tb.join.table_slot = b - 5;
        pl.groups[0].bindings.push_back(tb);
    }

    // Group 1: b0 root constants, b1 direct CBV, b2..b4 table CBVs, b5 ReadOnlyStorage (ineligible).
    pl.groups[1].bindings.push_back(
        {make_layout_entry(0, kVis, GpuBindingLayoutType::Buffer, kUniform), make_join(0, d3d::DescriptorRangeType::Cbv, 10, true)});
    pl.groups[1].bindings.push_back(
        {make_layout_entry(1, kVis, GpuBindingLayoutType::Buffer, kUniform), make_join(1, d3d::DescriptorRangeType::Cbv, 11)});
    for (uint32_t b = 2; b <= 4; ++b) {
        bridge::LayoutBinding tb{};
        tb.entry = make_layout_entry(b, kVis, GpuBindingLayoutType::Buffer, kUniform);
        tb.join = make_join(b, d3d::DescriptorRangeType::Cbv, 10 + b);
        tb.join.table_parameter = 1;
        tb.join.table_slot = b - 2;
        pl.groups[1].bindings.push_back(tb);
    }
    pl.groups[1].bindings.push_back(
        {make_layout_entry(5, kVis, GpuBindingLayoutType::Buffer, kRoStorage), make_join(5, d3d::DescriptorRangeType::Srv, 0)});

    std::vector<uint8_t> mod1;
    dyn_cbv::promote_layout_dynamic_uniforms(pl.groups, true, &mod1);
    CHECK(mod1.size() == 2 && mod1[0] == 1 && mod1[1] == 1);

    auto has_dyn = [](const bridge::LayoutBinding& lb) -> bool {
        return (lb.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u;
    };
    uint32_t total_dyn = 0;
    for (const auto& g : pl.groups) {
        for (const auto& lb : g.bindings) {
            total_dyn += has_dyn(lb) ? 1u : 0u;
        }
    }
    CHECK(total_dyn == dyn_cbv::kMaxDynamicUniformBuffers);
    // Group 0: b0 (RC), b2..b4 (direct), b5..b6 (table) dynamic; b1 (array) and b7 (overflow) static.
    CHECK(has_dyn(pl.groups[0].bindings[0]));
    CHECK(!has_dyn(pl.groups[0].bindings[1]));
    CHECK(has_dyn(pl.groups[0].bindings[2]) && has_dyn(pl.groups[0].bindings[3]) && has_dyn(pl.groups[0].bindings[4]));
    CHECK(has_dyn(pl.groups[0].bindings[5]) && has_dyn(pl.groups[0].bindings[6]));
    CHECK(!has_dyn(pl.groups[0].bindings[7]));
    // Group 1: b0 (RC), b1 (direct) dynamic; b2..b4 (overflow table) and b5 (ReadOnlyStorage) static.
    CHECK(has_dyn(pl.groups[1].bindings[0]) && has_dyn(pl.groups[1].bindings[1]));
    CHECK(!has_dyn(pl.groups[1].bindings[2]) && !has_dyn(pl.groups[1].bindings[3]) && !has_dyn(pl.groups[1].bindings[4]));
    CHECK(!has_dyn(pl.groups[1].bindings[5]));

    // Second call (prewarm round-trip): exact same flags, zero further modifications.
    std::vector<uint8_t> flags_before;
    for (const auto& g : pl.groups) {
        for (const auto& lb : g.bindings) {
            flags_before.push_back(lb.entry.flags);
        }
    }
    std::vector<uint8_t> mod2;
    dyn_cbv::promote_layout_dynamic_uniforms(pl.groups, true, &mod2);
    CHECK(mod2.size() == 2 && mod2[0] == 0 && mod2[1] == 0);
    size_t idx = 0;
    for (const auto& g : pl.groups) {
        for (const auto& lb : g.bindings) {
            CHECK(lb.entry.flags == flags_before[idx++]);
        }
    }

    // Verify StateBridgeDevice clears CreateBindGroupLayout::content_id on modified group while keeping PL content_id.
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(1000), &states);
    constexpr uint32_t kCb = 300;
    constexpr uint64_t kCs = 0xCA01ull, kCbVa = 0x400000ull;
    dev.register_buffer(kCb, kCbVa, 4096);
    dev.register_shader_module(kCs, 10);
    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::Cbv;
    rsd.parameters.push_back(rp);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc cs_pl{};
    cs_pl.content_id = 0x5555ull;
    bridge::GroupLayoutDesc cs_g{};
    cs_g.content_id = 0x4444ull;
    cs_g.bindings.push_back(
        {make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform, 256),
         make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    cs_pl.groups.push_back(cs_g);
    dev.register_pipeline_layout(kCs, 0, cs_pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge cl(dev, enc);
    CHECK(cl.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    cl.SetComputePipelineState(cpso.get());
    CHECK(cl.SetComputeRootConstantBufferView(0, kCbVa + 256) == d3d::Status::Ok);
    cl.Dispatch(1, 1, 1);
    cl.Close();
    const auto pkts = decode(enc);
    bool saw_bgl = false, saw_pl = false;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::CreateBindGroupLayout) {
            const auto bgl = pod<GpuCreateBindGroupLayoutPayload>(p);
            const auto e0 = pod<GpuBindGroupLayoutEntry>(p, sizeof(bgl));
            CHECK(bgl.content_id == 0u);
            CHECK((e0.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u);
            saw_bgl = true;
        } else if (p.opcode == GpuOpcode::CreatePipelineLayout) {
            CHECK(pod<GpuCreatePipelineLayoutPayload>(p).content_id == 0x5555ull);
            saw_pl = true;
        }
    }
    CHECK(saw_bgl && saw_pl);
}

// ------------------------------------------------------------------------------------------------
// Test 2: 100 draws advancing Root CBV at 256B steps -> 1 CreateBindGroup2, 100 SetBindGroup2,
//         plus identical-offset 101st draw deduplicated.
// ------------------------------------------------------------------------------------------------
void test_100_draws_share_one_bind_group() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(2000), &states);
    constexpr uint32_t kRt = 100, kVb = 200, kCb = 300;
    constexpr uint64_t kVs = 0xA101ull, kPs = 0xA102ull, kCbVa = 0x500000ull;
    dev.register_texture(kRt, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_buffer(kCb, kCbVa, 131072);  // 128 KiB -> first 100 * 256B = 25.6 KiB all have 64 KiB remaining
    dev.register_shader_module(kVs, 1);
    dev.register_shader_module(kPs, 2);
    d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 1, false);
    CHECK(heaps.create_render_target_view(kRt, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::Cbv;
    rsd.parameters.push_back(rp);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc g{};
    g.bindings.push_back(
        {make_layout_entry(0, GpuShaderStageBits::Vertex, GpuBindingLayoutType::Buffer,
                           static_cast<uint8_t>(GpuBufferBindingType::Uniform), 256),
         make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kVs, kPs, pl);
    auto gpso = dev.create_graphics_pipeline_state(make_gfx_pso_desc(kVs, kPs), &rs);
    CHECK(gpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    CHECK(list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const gpu::d3d12_xs::D3D12VertexBufferView vb{kVb, 0, 36, 12};
    list.IASetVertexBuffers(0, 1, &vb);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);

    for (uint32_t i = 0; i < 100; ++i) {
        CHECK(list.SetGraphicsRootConstantBufferView(0, kCbVa + uint64_t{i} * 256u) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
    }
    // 101st draw at identical offset 99*256: SetBindGroup2 must be elided.
    list.DrawInstanced(3, 1, 0, 0);
    list.Close();

    const auto pkts = decode(enc);
    const auto creates = collect_create_bind_groups(pkts);
    const auto sets = collect_set_bind_groups(pkts);
    CHECK(creates.size() == 1u);
    CHECK(creates[0].entries.size() == 1u);
    CHECK(creates[0].entries[0].resource_id == kCb && creates[0].entries[0].offset == 0u &&
          creates[0].entries[0].size == 65536u);
    CHECK(sets.size() == 100u);
    for (uint32_t i = 0; i < 100u && i < sets.size(); ++i) {
        CHECK(sets[i].bind_group_id == creates[0].id);
        CHECK(sets[i].dyn_offsets.size() == 1u && sets[i].dyn_offsets[0] == i * 256u);
    }
    CHECK(list.stats().bind_groups_created == 1u);
    CHECK(list.stats().bind_groups_shared == 99u);
}

// ------------------------------------------------------------------------------------------------
// Test 3: 16B-aligned Xbox CBVs via relocate_uniform into shared chunk -> 1 CreateBindGroup2
//         (offset=0), N SetBindGroup2 with home offsets, allow_warm == true in device-shared mode.
// ------------------------------------------------------------------------------------------------
void test_relocated_cbvs_share_one_warm_bind_group() {
    d3d::DescriptorHeapRegistry heaps;
    heaps.set_cbv_alignment(16);
    d3d::ResourceStateRegistry states;

    constexpr uint32_t kRt = 100, kVb = 200, kCb = 300, kRelocChunk = 777;
    constexpr uint64_t kVs = 0xB101ull, kPs = 0xB102ull, kCbVa = 0x600000ull, kChunkVa = 0x900000ull;
    uint32_t reloc_calls = 0;
    std::unordered_map<uint32_t, std::vector<Packet>> deferred_objs;

    bridge::BridgeOptions opts = make_options(3000);
    opts.defer_device_object = [&](uint32_t id, gpu::CommandEncoder& create_enc) {
        deferred_objs[id] = decode(create_enc);
    };
    opts.relocate_uniform = [&](uint64_t, uint64_t, uint64_t, uint32_t* id, uint64_t* offset) {
        *id = kRelocChunk;
        *offset = uint64_t{reloc_calls++} * 256u;
        return true;
    };

    bridge::StateBridgeDevice dev(heaps, opts, &states);
    dev.register_texture(kRt, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_buffer(kCb, kCbVa, 4096);
    dev.register_buffer(kRelocChunk, kChunkVa, 1u << 20);
    dev.register_shader_module(kVs, 1);
    dev.register_shader_module(kPs, 2);

    d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 1, false);
    d3d::DescriptorHeap* cbv_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 8, true);
    CHECK(heaps.create_render_target_view(kRt, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
    for (uint32_t i = 0; i < 5; ++i) {
        const d3d::ConstantBufferViewDesc cv{kCbVa + 0x10u + uint64_t{i} * 0x20u, 96u};
        CHECK(heaps.create_constant_buffer_view(&cv, cbv_heap->cpu_handle(i)) == d3d::Status::Ok);
    }

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc rng{};
    rng.range_type = d3d::DescriptorRangeType::Cbv;
    rng.num_descriptors = 1;
    tbl.ranges.push_back(rng);
    rsd.parameters.push_back(tbl);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc g{};
    g.bindings.push_back(
        {make_layout_entry(0, GpuShaderStageBits::Vertex, GpuBindingLayoutType::Buffer,
                           static_cast<uint8_t>(GpuBufferBindingType::Uniform), 256),
         make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kVs, kPs, pl);
    auto gpso = dev.create_graphics_pipeline_state(make_gfx_pso_desc(kVs, kPs), &rs);
    CHECK(gpso != nullptr);

    uint32_t shared_bg_id = 0;
    {
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(dev, enc);
        d3d::DescriptorHeap* vis[] = {cbv_heap};
        CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
        CHECK(list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
        list.SetPipelineState(gpso.get());
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        const gpu::d3d12_xs::D3D12VertexBufferView vb{kVb, 0, 36, 12};
        list.IASetVertexBuffers(0, 1, &vb);
        const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
        list.OMSetRenderTargets(1, &rtv0, false, nullptr);

        for (uint32_t i = 0; i < 5; ++i) {
            CHECK(list.SetGraphicsRootDescriptorTable(0, cbv_heap->gpu_handle(i)) == d3d::Status::Ok);
            list.DrawInstanced(3, 1, 0, 0);
        }
        list.Close();

        CHECK(list.stats().bind_groups_created == 1u);
        CHECK(list.stats().bind_groups_shared == 4u);
        const auto sets = collect_set_bind_groups(decode(enc));
        CHECK(sets.size() == 5u);
        shared_bg_id = sets[0].bind_group_id;
        for (uint32_t i = 0; i < 5u && i < sets.size(); ++i) {
            CHECK(sets[i].bind_group_id == shared_bg_id);
            CHECK(sets[i].dyn_offsets.size() == 1u && sets[i].dyn_offsets[0] == i * 256u);
        }
        CHECK(deferred_objs.count(shared_bg_id) == 1u);
        const auto bg_creates = collect_create_bind_groups(deferred_objs[shared_bg_id]);
        CHECK(bg_creates.size() == 1u && bg_creates[0].entries.size() == 1u);
        CHECK(bg_creates[0].entries[0].resource_id == kRelocChunk && bg_creates[0].entries[0].offset == 0u &&
              bg_creates[0].entries[0].size == 256u);
    }
    // Command list destroyed: relocated dynamic-CBV bind group MUST park cleanly in the warm pool (allow_warm == true).
    CHECK(dev.warm_shared_bind_group_count() == 1u);
}

// ------------------------------------------------------------------------------------------------
// Test 4: Mixed [CBV0, RootConstants1, CBV3] registered out of order -> dynamic_offset_count == 3
//         in exact ascending binding order [0, 1, 3].
// ------------------------------------------------------------------------------------------------
void test_mixed_cbv_and_root_constants_order() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(4000), &states);
    constexpr uint32_t kCbA = 301, kCbB = 302;
    constexpr uint64_t kCs = 0xC101ull, kVaA = 0x700000ull, kVaB = 0x800000ull;
    dev.register_buffer(kCbA, kVaA, 131072);
    dev.register_buffer(kCbB, kVaB, 131072);
    dev.register_shader_module(kCs, 1);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc p0{};
    p0.parameter_type = d3d::RootParameterType::Cbv;
    p0.shader_register = 0;
    d3d::RootParameterDesc p1{};
    p1.parameter_type = d3d::RootParameterType::Constants32Bit;
    p1.shader_register = 1;
    p1.num_32bit_values = 4;
    d3d::RootParameterDesc p2{};
    p2.parameter_type = d3d::RootParameterType::Cbv;
    p2.shader_register = 3;
    rsd.parameters = {p0, p1, p2};
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc g{};
    constexpr uint8_t kUniform = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    // Intentionally unsorted: binding 3, binding 0, binding 1.
    g.bindings.push_back(
        {make_layout_entry(3, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform, 256),
         make_join(3, d3d::DescriptorRangeType::Cbv, 3)});
    g.bindings.push_back(
        {make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform, 256),
         make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    g.bindings.push_back(
        {make_layout_entry(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform),
         make_join(1, d3d::DescriptorRangeType::Cbv, 1, true)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());

    const uint32_t rc1[4] = {1, 2, 3, 4};
    CHECK(list.SetComputeRootConstantBufferView(0, kVaA + 0x200u) == d3d::Status::Ok);
    CHECK(list.SetComputeRoot32BitConstants(1, 4, rc1, 0) == d3d::Status::Ok);
    CHECK(list.SetComputeRootConstantBufferView(2, kVaB + 0x600u) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);

    const uint32_t rc2[4] = {5, 6, 7, 8};
    CHECK(list.SetComputeRootConstantBufferView(0, kVaA + 0x400u) == d3d::Status::Ok);
    CHECK(list.SetComputeRoot32BitConstants(1, 4, rc2, 0) == d3d::Status::Ok);
    CHECK(list.SetComputeRootConstantBufferView(2, kVaB + 0x800u) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    const auto pkts = decode(enc);
    const auto creates = collect_create_bind_groups(pkts);
    const auto sets = collect_set_bind_groups(pkts);
    CHECK(creates.size() == 1u && creates[0].entries.size() == 3u);
    CHECK(creates[0].entries[0].binding == 0u && creates[0].entries[0].resource_id == kCbA &&
          creates[0].entries[0].offset == 0u);
    CHECK(creates[0].entries[1].binding == 1u && creates[0].entries[1].offset == 0u);
    CHECK(creates[0].entries[2].binding == 3u && creates[0].entries[2].resource_id == kCbB &&
          creates[0].entries[2].offset == 0u);
    CHECK(sets.size() == 2u);
    CHECK(sets[0].bind_group_id == creates[0].id && sets[1].bind_group_id == creates[0].id);
    CHECK(sets[0].dyn_offsets.size() == 3u && sets[1].dyn_offsets.size() == 3u);
    CHECK(sets[0].dyn_offsets[0] == 0x200u && sets[0].dyn_offsets[2] == 0x600u);
    CHECK(sets[1].dyn_offsets[0] == 0x400u && sets[1].dyn_offsets[2] == 0x800u);
    CHECK(sets[0].dyn_offsets[1] != sets[1].dyn_offsets[1]);  // root constants advanced in ring
}

// ------------------------------------------------------------------------------------------------
// Test 5: Tail-of-buffer safety (16 KiB buffer) + unaligned null fallback + direct edge-case checks
//         for size == 0, offset > 4 GiB, and offset + size > allocated.
// ------------------------------------------------------------------------------------------------
void test_tail_safety_and_non_liftable_fallbacks() {
    d3d::DescriptorHeapRegistry heaps;
    heaps.set_cbv_alignment(16);
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(5000), &states);
    constexpr uint32_t kCb = 300;
    constexpr uint64_t kCs = 0xD101ull, kCbVa = 0x500000ull;
    dev.register_buffer(kCb, kCbVa, 16384);  // 16 KiB
    dev.register_shader_module(kCs, 1);

    d3d::DescriptorHeap* cbv_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 8, true);
    const d3d::ConstantBufferViewDesc cv0{kCbVa + 0u, 4096u};
    const d3d::ConstantBufferViewDesc cv1{kCbVa + 12288u, 4096u};
    const d3d::ConstantBufferViewDesc cv2{kCbVa + 16128u, 256u};
    const d3d::ConstantBufferViewDesc cv_unaligned{kCbVa + 0x40u, 256u};
    CHECK(heaps.create_constant_buffer_view(&cv0, cbv_heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_constant_buffer_view(&cv1, cbv_heap->cpu_handle(1)) == d3d::Status::Ok);
    CHECK(heaps.create_constant_buffer_view(&cv2, cbv_heap->cpu_handle(2)) == d3d::Status::Ok);
    CHECK(heaps.create_constant_buffer_view(&cv_unaligned, cbv_heap->cpu_handle(3)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc rng{};
    rng.range_type = d3d::DescriptorRangeType::Cbv;
    rng.num_descriptors = 1;
    tbl.ranges.push_back(rng);
    rsd.parameters.push_back(tbl);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc g{};
    g.bindings.push_back(
        {make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                           static_cast<uint8_t>(GpuBufferBindingType::Uniform), 256),
         make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    d3d::DescriptorHeap* vis[] = {cbv_heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    for (uint32_t slot = 0; slot < 4; ++slot) {
        CHECK(list.SetComputeRootDescriptorTable(0, cbv_heap->gpu_handle(slot)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
    }
    list.Close();

    const auto pkts = decode(enc);
    const auto creates = collect_create_bind_groups(pkts);
    const auto sets = collect_set_bind_groups(pkts);
    // 3 bind groups: (buf, 0, 4096) shared by slots 0 & 1; (buf, 0, 256) for tail slot 2; null (0, 0, 0) for slot 3.
    CHECK(creates.size() == 3u);
    CHECK(creates[0].entries[0].resource_id == kCb && creates[0].entries[0].offset == 0u &&
          creates[0].entries[0].size == 4096u);
    CHECK(creates[1].entries[0].resource_id == kCb && creates[1].entries[0].offset == 0u &&
          creates[1].entries[0].size == 256u);
    CHECK(creates[2].entries[0].resource_id == 0u && creates[2].entries[0].offset == 0u);
    CHECK(sets.size() == 4u);
    CHECK(sets[0].bind_group_id == creates[0].id && sets[0].dyn_offsets == (std::vector<uint32_t>{0u}));
    CHECK(sets[1].bind_group_id == creates[0].id && sets[1].dyn_offsets == (std::vector<uint32_t>{12288u}));
    CHECK(sets[2].bind_group_id == creates[1].id && sets[2].dyn_offsets == (std::vector<uint32_t>{16128u}));
    CHECK(sets[3].bind_group_id == creates[2].id && sets[3].dyn_offsets == (std::vector<uint32_t>{0u}));

    // Direct lift_dynamic_buffer_offsets edge cases: size==0, >4GiB offset, and offset+size > allocated.
    GpuBindGroupLayoutEntry le =
        make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                          static_cast<uint8_t>(GpuBufferBindingType::Uniform));
    le.flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
    d3d::BindGroupEntry ce{};
    ce.binding = 0;
    ce.kind = d3d::BindResourceKind::Buffer;
    ce.resource_id = 42;
    dyn_cbv::PendingState st{};

    // Case A: size == 0 (kWholeSize) must NEVER be lifted.
    GpuBindGroupEntry2 e_whole{};
    e_whole.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e_whole.resource_id = 42;
    e_whole.offset = 512;
    e_whole.size = 0;
    const std::span<const GpuBindGroupLayoutEntry> le_span(&le, 1u);
    const std::span<const d3d::BindGroupEntry> ce_span(&ce, 1u);
    const std::span<const d3d::CachedBindGroup::Relocation> no_relocs{};
    dyn_cbv::lift_dynamic_buffer_offsets(le_span, ce_span, std::span<GpuBindGroupEntry2>(&e_whole, 1u), no_relocs,
                                         [](uint32_t) -> uint64_t { return 4096u; }, &st);
    CHECK(e_whole.offset == 512u && st.offsets == (std::vector<uint32_t>{0u}));

    // Case B: offset > 0xFFFFFF00 (> 4 GiB) must NEVER be truncated/lifted.
    GpuBindGroupEntry2 e_big{};
    e_big.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e_big.resource_id = 42;
    e_big.offset = 0x100000100ull;
    e_big.size = 256;
    dyn_cbv::lift_dynamic_buffer_offsets(le_span, ce_span, std::span<GpuBindGroupEntry2>(&e_big, 1u), no_relocs,
                                         [](uint32_t) -> uint64_t { return 0x200000000ull; }, &st);
    CHECK(e_big.offset == 0x100000100ull && st.offsets == (std::vector<uint32_t>{0u}));

    // Case C: offset + size > allocated must NOT be lifted.
    GpuBindGroupEntry2 e_oob{};
    e_oob.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e_oob.resource_id = 42;
    e_oob.offset = 3840;
    e_oob.size = 512;
    dyn_cbv::lift_dynamic_buffer_offsets(le_span, ce_span, std::span<GpuBindGroupEntry2>(&e_oob, 1u), no_relocs,
                                         [](uint32_t) -> uint64_t { return 4096u; }, &st);
    CHECK(e_oob.offset == 3840u && st.offsets == (std::vector<uint32_t>{0u}));
}

// ------------------------------------------------------------------------------------------------
// Test 6: refresh_memory_bind_groups in-place dynamic-offset patching (0 new CreateBindGroup2,
//         root constants untouched) vs texture ID change (rebuilds BG & patches both).
// ------------------------------------------------------------------------------------------------
void test_refresh_memory_bind_groups_in_place_dyn_patch() {
    d3d::DescriptorHeapRegistry heaps;
    heaps.set_cbv_alignment(16);
    d3d::ResourceStateRegistry states;
    struct Holder {
        std::unique_ptr<TestSlotSource> src;
    } holder;
    struct Forward final : d3d::DescriptorSlotSource {
        Holder* h = nullptr;
        bool reads(const d3d::DescriptorHeap& heap) const override { return h->src && h->src->reads(heap); }
        bool snapshot(const d3d::DescriptorHeap& heap, uint32_t f, uint32_t c,
                      std::vector<uint8_t>* o) const override {
            return h->src->snapshot(heap, f, c, o);
        }
        d3d::ViewDescriptor view(const d3d::DescriptorHeap& heap, uint32_t i,
                                 d3d::DescriptorRangeType r) const override {
            return h->src->view(heap, i, r);
        }
        bool sampler(const d3d::DescriptorHeap& heap, uint32_t i, d3d::SamplerDesc* o) const override {
            return h->src->sampler(heap, i, o);
        }
    } forward;
    forward.h = &holder;

    bridge::BridgeOptions opts = make_options(6000);
    opts.slot_source = &forward;
    bridge::StateBridgeDevice dev(heaps, opts, &states);
    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 8, true);
    holder.src = std::make_unique<TestSlotSource>(dev, heap);

    constexpr uint32_t kCb = 300, kTex1 = 401, kTex2 = 402;
    constexpr uint64_t kCs = 0xE101ull, kCbVa = 0x500000ull;
    dev.register_buffer(kCb, kCbVa, 8192);
    bridge::TextureInfo t1{pso::DxgiFormat::R8G8B8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    t1.gpu_va = 0x7E00'0001'0000ull;
    bridge::TextureInfo t2 = t1;
    t2.gpu_va = 0x7E00'0002'0000ull;
    dev.register_texture(kTex1, t1);
    dev.register_texture(kTex2, t2);
    dev.register_shader_module(kCs, 1);

    // Slot 0: CBV (size 256 at kCbVa + 0x200), Slot 1: SRV (kTex1).
    uint32_t cb[4] = {};
    bridge::constant_buffer_words(kCbVa + 0x200u, 256u, cb);
    holder.src->write(0, cb, sizeof(cb));

    auto write_tex = [&](uint32_t tex_id) {
        d3d::ViewDescriptor v{};
        v.kind = d3d::DescriptorKind::Srv;
        v.resource_id = tex_id;
        v.format = 28;
        v.dimension = d3d::ViewDimension::Texture2D;
        v.mip_levels = 1;
        uint32_t tw[8] = {};
        CHECK(bridge::view_words(dev, v, tw) == bridge::WordsStatus::Ok);
        holder.src->write(1, tw, sizeof(tw));
    };
    write_tex(kTex1);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc r_cbv{};
    r_cbv.range_type = d3d::DescriptorRangeType::Cbv;
    r_cbv.num_descriptors = 1;
    r_cbv.base_shader_register = 0;
    d3d::DescriptorRangeDesc r_srv{};
    r_srv.range_type = d3d::DescriptorRangeType::Srv;
    r_srv.num_descriptors = 1;
    r_srv.base_shader_register = 0;
    tbl.ranges = {r_cbv, r_srv};
    d3d::RootParameterDesc rc{};
    rc.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc.shader_register = 1;
    rc.num_32bit_values = 4;
    rsd.parameters = {tbl, rc};
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc g{};
    g.bindings.push_back(
        {make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                           static_cast<uint8_t>(GpuBufferBindingType::Uniform), 256),
         make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    g.bindings.push_back(
        {make_layout_entry(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                           static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
         make_join(1, d3d::DescriptorRangeType::Cbv, 1, true)});
    g.bindings.push_back(
        {make_layout_entry(2, GpuShaderStageBits::Compute, GpuBindingLayoutType::Texture,
                           static_cast<uint8_t>(GpuTextureSampleType::Float), 0,
                           static_cast<uint8_t>(GpuTextureViewDimension::Dim2D)),
         make_join(2, d3d::DescriptorRangeType::Srv, 0)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    d3d::DescriptorHeap* vis[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    const uint32_t rc_vals[4] = {11u, 22u, 33u, 44u};
    CHECK(list.SetComputeRoot32BitConstants(1, 4, rc_vals, 0) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    const auto sets_before = collect_set_bind_groups(decode(enc));
    CHECK(sets_before.size() == 1u && sets_before[0].dyn_offsets.size() == 2u);
    const uint32_t bg_id_1 = sets_before[0].bind_group_id;
    const uint32_t rc_off = sets_before[0].dyn_offsets[1];
    CHECK(sets_before[0].dyn_offsets[0] == 0x200u);

    // Mutate ONLY the CBV offset (0x200 -> 0x600, same buffer & size, same texture kTex1).
    bridge::constant_buffer_words(kCbVa + 0x600u, 256u, cb);
    holder.src->write(0, cb, sizeof(cb));
    gpu::CommandEncoder prelude1;
    CHECK(list.refresh_memory_bind_groups(prelude1) == 1u);
    list.mark_submitted();
    CHECK(prelude1.size() == 0u);  // zero new CreateBindGroup2
    CHECK(list.stats().bind_groups_refresh_dyn_patched == 1u);
    CHECK(list.stats().bind_groups_refresh_created == 0u);
    const auto sets_after1 = collect_set_bind_groups(decode(enc));
    CHECK(sets_after1.size() == 1u && sets_after1[0].bind_group_id == bg_id_1);
    CHECK(sets_after1[0].dyn_offsets.size() == 2u && sets_after1[0].dyn_offsets[0] == 0x600u &&
          sets_after1[0].dyn_offsets[1] == rc_off);  // root constant offset untouched

    // Mutate BOTH texture (kTex1 -> kTex2) AND CBV offset (0x600 -> 0xA00): static entries changed!
    bridge::constant_buffer_words(kCbVa + 0xA00u, 256u, cb);
    holder.src->write(0, cb, sizeof(cb));
    write_tex(kTex2);
    gpu::CommandEncoder prelude2;
    CHECK(list.refresh_memory_bind_groups(prelude2) == 1u);
    list.mark_submitted();
    CHECK(list.stats().bind_groups_refresh_dyn_patched == 1u);  // did NOT take fast path
    const auto creates_after2 = collect_create_bind_groups(decode(enc));
    CHECK(creates_after2.size() == 1u && creates_after2[0].entries.size() == 3u);
    CHECK(creates_after2[0].entries[0].resource_id == kCb && creates_after2[0].entries[0].offset == 0u);
    CHECK(creates_after2[0].entries[2].resource_id == kTex2);
    const auto sets_after2 = collect_set_bind_groups(decode(enc));
    CHECK(sets_after2.size() == 1u && sets_after2[0].dyn_offsets.size() == 2u &&
          sets_after2[0].dyn_offsets[0] == 0xA00u && sets_after2[0].dyn_offsets[1] == rc_off);
}

// ------------------------------------------------------------------------------------------------
// Test 7: BridgeOptions::dynamic_uniform_offsets = false disables CBV promotion while keeping
//         RootConstants dynamic.
// ------------------------------------------------------------------------------------------------
void test_disable_option_keeps_cbv_static() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(7000, /*dynamic_uniform_offsets=*/false), &states);
    constexpr uint32_t kCb = 300;
    constexpr uint64_t kCs = 0xF101ull, kCbVa = 0x500000ull;
    dev.register_buffer(kCb, kCbVa, 4096);
    dev.register_shader_module(kCs, 1);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc p0{};
    p0.parameter_type = d3d::RootParameterType::Constants32Bit;
    p0.shader_register = 0;
    p0.num_32bit_values = 4;
    d3d::RootParameterDesc p1{};
    p1.parameter_type = d3d::RootParameterType::Cbv;
    p1.shader_register = 1;
    rsd.parameters = {p0, p1};
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc g{};
    constexpr uint8_t kUniform = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    g.bindings.push_back(
        {make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform),
         make_join(0, d3d::DescriptorRangeType::Cbv, 0, true)});
    g.bindings.push_back(
        {make_layout_entry(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer, kUniform, 256),
         make_join(1, d3d::DescriptorRangeType::Cbv, 1)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kCs, 0, pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &rs);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    const uint32_t rc[4] = {1u, 2u, 3u, 4u};
    CHECK(list.SetComputeRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
    CHECK(list.SetComputeRootConstantBufferView(1, kCbVa + 0x200u) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    const auto pkts = decode(enc);
    bool saw_bgl = false;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::CreateBindGroupLayout) {
            const auto bgl = pod<GpuCreateBindGroupLayoutPayload>(p);
            CHECK(bgl.entry_count == 2u);
            const auto e0 = pod<GpuBindGroupLayoutEntry>(p, sizeof(bgl));
            const auto e1 = pod<GpuBindGroupLayoutEntry>(p, sizeof(bgl) + sizeof(GpuBindGroupLayoutEntry));
            CHECK((e0.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u);
            CHECK((e1.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u);
            saw_bgl = true;
        }
    }
    CHECK(saw_bgl);
    const auto creates = collect_create_bind_groups(pkts);
    const auto sets = collect_set_bind_groups(pkts);
    CHECK(creates.size() == 1u && creates[0].entries.size() == 2u);
    CHECK(creates[0].entries[1].resource_id == kCb && creates[0].entries[1].offset == 0x200u);
    CHECK(sets.size() == 1u && sets[0].dyn_offsets.size() == 1u);
}

}  // namespace

int main() {
    test_budget_cap_priority_and_prewarm_idempotence();
    test_100_draws_share_one_bind_group();
    test_relocated_cbvs_share_one_warm_bind_group();
    test_mixed_cbv_and_root_constants_order();
    test_tail_safety_and_non_liftable_fallbacks();
    test_refresh_memory_bind_groups_in_place_dyn_patch();
    test_disable_option_keeps_cbv_static();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_dynamic_cbv_offsets: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dynamic_cbv_offsets: OK\n");
    return 0;
}
