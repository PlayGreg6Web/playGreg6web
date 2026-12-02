#include "gpu/state_bridge.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;
namespace gpu = playgta6::gpu;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_state_bridge_indirect_redirects.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t offset = 0) {
    std::vector<Packet> out;
    const uint8_t* base = enc.data();
    const size_t total = enc.size();
    while (offset + sizeof(GpuPacketHeader) <= total) {
        GpuPacketHeader h{};
        std::memcpy(&h, base + offset, sizeof(h));
        if (offset + sizeof(h) + h.payload_bytes > total) {
            break;
        }
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(base + offset + sizeof(h), base + offset + sizeof(h) + h.payload_bytes);
        out.push_back(std::move(p));
        offset += sizeof(h) + h.payload_bytes;
    }
    return out;
}

template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    T v{};
    if (offset + sizeof(T) <= p.payload.size()) {
        std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    }
    return v;
}

bridge::BridgeOptions counting_options(uint32_t start = 1000) {
    auto next = std::make_shared<std::atomic<uint32_t>>(start);
    bridge::BridgeOptions o;
    o.id_allocator = [next]() { return next->fetch_add(1, std::memory_order_relaxed); };
    return o;
}

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, uint32_t visibility, GpuBindingLayoutType type,
                                     uint8_t binding_type, uint8_t view_dimension = 0, uint8_t flags = 0) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = visibility;
    e.type = static_cast<uint8_t>(type);
    e.binding_type = binding_type;
    e.view_dimension = view_dimension;
    e.flags = flags;
    return e;
}

d3d::ShaderBinding join(uint32_t binding, d3d::DescriptorRangeType cls, uint32_t reg, bool root_constants = false,
                        uint32_t space = 0) {
    d3d::ShaderBinding s{};
    s.binding = binding;
    s.register_class = cls;
    s.shader_register = reg;
    s.register_space = space;
    s.root_constants = root_constants;
    return s;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& heaps, d3d::DescriptorHeapType type, uint32_t cap,
                               bool visible) {
    d3d::DescriptorHeapDesc d{};
    d.type = type;
    d.num_descriptors = cap;
    d.flags = visible ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None;
    d3d::DescriptorHeap* h = nullptr;
    CHECK(heaps.create_heap(d, &h) == d3d::Status::Ok && h != nullptr);
    return h;
}

void test_execute_indirect_compute_storage_redirect_format_conversion() {
    struct Case {
        GpuStorageTextureAccess access;
        bool expect_copy_out;
    };
    const Case cases[] = {
        {GpuStorageTextureAccess::WriteOnly, true},
        {GpuStorageTextureAccess::ReadWrite, true},
        {GpuStorageTextureAccess::ReadOnly, false},
    };
    for (const Case& c : cases) {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::StateBridgeDevice device(heaps, counting_options(2000), &states);

        constexpr uint32_t kTex = 301;
        constexpr uint32_t kArgs = 401;
        constexpr uint64_t kCs = 0x9101ull;
        bridge::TextureInfo tex{pso::DxgiFormat::R16G16B16A16_FLOAT, 32, 16, 1, 1, 1, GpuTextureDimension::Dim2D,
                                false};
        tex.storage = true;
        device.register_texture(kTex, tex);
        device.register_buffer(kArgs, 0x20000, 256);
        device.register_shader_module(kCs, 10);

        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(tex.format);
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::RootSignatureDesc rs;
        d3d::RootParameterDesc table;
        table.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc range;
        range.range_type = d3d::DescriptorRangeType::Uav;
        range.num_descriptors = 1;
        table.ranges.push_back(range);
        rs.parameters.push_back(table);
        d3d::RootSignature root;
        CHECK(d3d::RootSignature::build(rs, &root).ok());

        bridge::PipelineLayoutDesc layout;
        bridge::GroupLayoutDesc group;
        GpuBindGroupLayoutEntry entry =
            layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                         static_cast<uint8_t>(c.access), static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
        entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
        group.bindings.push_back({entry, join(0, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(group);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc desc;
        desc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(desc, &root);
        CHECK(cpso != nullptr && cpso->pipeline_id() != 0);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);

        bridge::IndirectExecution ie{};
        ie.kind = bridge::IndirectKind::Dispatch;
        ie.max_count = 2;
        ie.stride = 12;
        ie.args_buffer = kArgs;
        CHECK(list.ExecuteIndirect(ie));
        CHECK(list.stats().indirect_skipped == 0);
        CHECK(list.stats().indirect_executions == 1);
        CHECK(list.stats().indirect_commands == 2);
        CHECK(list.stats().storage_views_converted == 1);
        CHECK(list.stats().storage_conversions == (c.expect_copy_out ? 2u : 1u));

        // Verify a second consecutive indirect dispatch cleanly re-binds the stage pipeline/group.
        const size_t mark2 = enc.size();
        CHECK(list.ExecuteIndirect(ie));
        CHECK(list.stats().indirect_skipped == 0);
        CHECK(list.stats().indirect_executions == 2);
        list.Close();

        // Inspect the first ExecuteIndirect packet slice strictly.
        const std::vector<Packet> first = decode(enc);
        std::vector<size_t> clamp_or_conv_dispatches;
        std::vector<size_t> indirect_positions;
        std::vector<uint32_t> indirect_pipelines;
        size_t first_count = 0;
        {
            size_t off = 0;
            while (off < mark2 && off + sizeof(GpuPacketHeader) <= enc.size()) {
                GpuPacketHeader h{};
                std::memcpy(&h, enc.data() + off, sizeof(h));
                off += sizeof(h) + h.payload_bytes;
                ++first_count;
            }
        }
        uint32_t cur_pipe = 0;
        uint32_t cur_g0 = 0;
        uint32_t stage_bg = 0;
        uint32_t intermediate = 0;
        for (size_t i = 0; i < first_count; ++i) {
            const Packet& pk = first[i];
            if (pk.opcode == GpuOpcode::CreateTexture2) {
                intermediate = pod<GpuCreateTexture2Payload>(pk).id;
            } else if (pk.opcode == GpuOpcode::CreateBindGroup2 && stage_bg == 0) {
                const auto hdr = pod<GpuCreateBindGroup2Payload>(pk);
                const auto e0 = pod<GpuBindGroupEntry2>(pk, sizeof(hdr));
                if (e0.resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView) &&
                    e0.resource_id == intermediate && intermediate != 0) {
                    stage_bg = hdr.id;
                }
            } else if (pk.opcode == GpuOpcode::SetComputePipeline) {
                cur_pipe = pod<GpuSetComputePipelinePayload>(pk).pipeline_id;
            } else if (pk.opcode == GpuOpcode::SetBindGroup2) {
                const auto s = pod<GpuSetBindGroup2Payload>(pk);
                if (s.group_index == 0) {
                    cur_g0 = s.bind_group_id;
                }
            } else if (pk.opcode == GpuOpcode::DispatchCompute) {
                clamp_or_conv_dispatches.push_back(i);
            } else if (pk.opcode == GpuOpcode::DispatchIndirect) {
                indirect_positions.push_back(i);
                indirect_pipelines.push_back(cur_pipe);
                CHECK(cur_g0 == stage_bg && stage_bg != 0);
            }
        }
        CHECK(intermediate != 0 && intermediate != kTex);
        CHECK(indirect_positions.size() == 2);
        CHECK(indirect_pipelines.size() == 2 && indirect_pipelines[0] == cpso->pipeline_id() &&
              indirect_pipelines[1] == cpso->pipeline_id());
        // Dispatches: [0] indirect clamp, [1] copy-in, then 2x DispatchIndirect, then [2] copy-out (if writable).
        const size_t expected_compute_dispatches = c.expect_copy_out ? 3u : 2u;
        CHECK(clamp_or_conv_dispatches.size() == expected_compute_dispatches);
        if (clamp_or_conv_dispatches.size() == expected_compute_dispatches && indirect_positions.size() == 2) {
            CHECK(clamp_or_conv_dispatches[0] < clamp_or_conv_dispatches[1]);
            CHECK(clamp_or_conv_dispatches[1] < indirect_positions[0]);
            CHECK(indirect_positions[0] < indirect_positions[1]);
            if (c.expect_copy_out) {
                CHECK(indirect_positions[1] < clamp_or_conv_dispatches[2]);
            }
        }
        // Second ExecuteIndirect must also emit 2 DispatchIndirect with the stage pipeline bound.
        const std::vector<Packet> second = decode(enc, mark2);
        uint32_t second_indirects = 0;
        uint32_t pipe2 = 0;
        for (const Packet& pk : second) {
            if (pk.opcode == GpuOpcode::SetComputePipeline) {
                pipe2 = pod<GpuSetComputePipelinePayload>(pk).pipeline_id;
            } else if (pk.opcode == GpuOpcode::DispatchIndirect) {
                CHECK(pipe2 == cpso->pipeline_id());
                ++second_indirects;
            }
        }
        CHECK(second_indirects == 2);
    }
}

void test_execute_indirect_compute_render_copy_out_redirect() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts = counting_options(3000);
    opts.features = pso::WgpuFeature::Rg11b10UfloatRenderable;
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kHdr = 310;
    constexpr uint32_t kArgs = 410;
    constexpr uint64_t kCs = 0x9102ull;
    bridge::TextureInfo tex{pso::DxgiFormat::R11G11B10_FLOAT, 64, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    tex.storage = false;
    tex.render_target = true;
    device.register_texture(kHdr, tex);
    device.register_buffer(kArgs, 0x30000, 128);
    device.register_shader_module(kCs, 11);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    d3d::ViewDesc vd{};
    vd.format = static_cast<uint32_t>(tex.format);
    vd.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kHdr, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry entry =
        layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                     static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly),
                     static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    entry.storage_format = 0;  // bridge picks preferred HDR storage intermediate
    group.bindings.push_back({entry, join(0, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc desc;
    desc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);

    bridge::IndirectExecution ie{};
    ie.kind = bridge::IndirectKind::Dispatch;
    ie.max_count = 1;
    ie.stride = 12;
    ie.args_buffer = kArgs;
    CHECK(list.ExecuteIndirect(ie));
    list.Close();

    CHECK(list.stats().indirect_skipped == 0);
    CHECK(list.stats().indirect_executions == 1);
    CHECK(list.stats().storage_views_converted == 1);
    CHECK(list.stats().storage_conversions == 2);  // copy-in compute + fullscreen render-out pass

    const std::vector<Packet> p = decode(enc);
    size_t clamp_pos = p.size();
    size_t copy_in_pos = p.size();
    size_t indirect_pos = p.size();
    size_t render_out_begin = p.size();
    size_t render_out_draw = p.size();
    size_t render_out_end = p.size();
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i].opcode == GpuOpcode::DispatchCompute) {
            if (clamp_pos == p.size()) {
                clamp_pos = i;
            } else if (copy_in_pos == p.size()) {
                copy_in_pos = i;
            }
        } else if (p[i].opcode == GpuOpcode::DispatchIndirect) {
            indirect_pos = i;
        } else if (p[i].opcode == GpuOpcode::BeginRenderPass) {
            render_out_begin = i;
            const auto rp = pod<GpuBeginRenderPassPayload>(p[i]);
            CHECK(rp.color_count == 1 && rp.color[0].texture_id == kHdr);
        } else if (p[i].opcode == GpuOpcode::Draw) {
            render_out_draw = i;
        } else if (p[i].opcode == GpuOpcode::EndRenderPass) {
            render_out_end = i;
        }
    }
    CHECK(clamp_pos < copy_in_pos && copy_in_pos < indirect_pos);
    CHECK(indirect_pos < render_out_begin && render_out_begin < render_out_draw && render_out_draw < render_out_end);
}

void test_execute_indirect_compute_depth_twin_redirect() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, counting_options(3500), &states);

    constexpr uint32_t kDepth = 320;
    constexpr uint32_t kArgs = 420;
    constexpr uint64_t kCs = 0x9103ull;
    bridge::TextureInfo tex{pso::DxgiFormat::D32_FLOAT, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    tex.depth_stencil = true;
    device.register_texture(kDepth, tex);
    device.register_buffer(kArgs, 0x35000, 128);
    device.register_shader_module(kCs, 12);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    d3d::ViewDesc vd{};
    vd.format = static_cast<uint32_t>(pso::DxgiFormat::R32_FLOAT);
    vd.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kDepth, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry entry =
        layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                     static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly),
                     static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Float);
    group.bindings.push_back({entry, join(0, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc desc;
    desc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);

    bridge::IndirectExecution ie{};
    ie.kind = bridge::IndirectKind::Dispatch;
    ie.max_count = 1;
    ie.stride = 12;
    ie.args_buffer = kArgs;
    CHECK(list.ExecuteIndirect(ie));
    list.Close();

    CHECK(list.stats().indirect_skipped == 0);
    CHECK(list.stats().depth_twin_bindings == 1);
    CHECK(list.stats().depth_twin_copies_in == 1);
    CHECK(list.stats().depth_twin_copies_out == 1);

    const std::vector<Packet> p = decode(enc);
    size_t twin_in_pos = p.size();
    size_t indirect_pos = p.size();
    size_t twin_out_rp = p.size();
    uint32_t dispatch_count = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i].opcode == GpuOpcode::DispatchCompute) {
            ++dispatch_count;
            if (dispatch_count == 2) {
                twin_in_pos = i;
            }
        } else if (p[i].opcode == GpuOpcode::DispatchIndirect) {
            indirect_pos = i;
        } else if (p[i].opcode == GpuOpcode::BeginRenderPass) {
            twin_out_rp = i;
            const auto rp = pod<GpuBeginRenderPassPayload>(p[i]);
            CHECK(rp.depth_stencil.texture_id == kDepth);
        }
    }
    CHECK(twin_in_pos < indirect_pos && indirect_pos < twin_out_rp && twin_out_rp < p.size());
}

void test_execute_indirect_compute_redirect_with_root_constants() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, counting_options(4000), &states);

    constexpr uint32_t kTex = 330;
    constexpr uint32_t kArgs = 430;
    constexpr uint64_t kCs = 0x9104ull;
    bridge::TextureInfo tex{pso::DxgiFormat::R16G16B16A16_FLOAT, 16, 16, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    tex.storage = true;
    device.register_texture(kTex, tex);
    device.register_buffer(kArgs, 0x40000, 256);
    device.register_shader_module(kCs, 13);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    d3d::ViewDesc vd{};
    vd.format = static_cast<uint32_t>(tex.format);
    vd.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc rc;
    rc.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc.shader_register = 0;
    rc.num_32bit_values = 4;
    rs.parameters.push_back(rc);
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    group.bindings.push_back({layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                           static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                              join(0, d3d::DescriptorRangeType::Cbv, 0, /*root_constants=*/true)});
    GpuBindGroupLayoutEntry uav_entry =
        layout_entry(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                     static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly),
                     static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    uav_entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
    group.bindings.push_back({uav_entry, join(1, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc desc;
    desc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    const uint32_t init_vals[4] = {1, 2, 3, 4};
    CHECK(list.SetComputeRoot32BitConstants(0, 4, init_vals, 0) == d3d::Status::Ok);
    CHECK(list.SetComputeRootDescriptorTable(1, heap->gpu_handle(0)) == d3d::Status::Ok);

    bridge::IndirectExecution ie{};
    ie.kind = bridge::IndirectKind::Dispatch;
    ie.max_count = 2;
    ie.stride = 20;  // 2 constant words + 3 dispatch words
    ie.args_buffer = kArgs;
    ie.work_word = 2;
    ie.constant_count = 1;
    ie.constants[0] = {0, 0, 2, 0};
    CHECK(list.ExecuteIndirect(ie));
    list.Close();

    CHECK(list.stats().indirect_skipped == 0);
    CHECK(list.stats().indirect_constant_executions == 1);
    CHECK(list.stats().indirect_constant_commands == 2);
    CHECK(list.stats().storage_conversions == 4);  // 2 commands * (copy-in + copy-out)

    const std::vector<Packet> p = decode(enc);
    uint32_t cur_pipe = 0;
    uint32_t cur_dyn_offset = 0xFFFFFFFFu;
    std::vector<uint32_t> dyn_offsets_at_indirect;
    for (const Packet& pk : p) {
        if (pk.opcode == GpuOpcode::SetComputePipeline) {
            cur_pipe = pod<GpuSetComputePipelinePayload>(pk).pipeline_id;
        } else if (pk.opcode == GpuOpcode::SetBindGroup2) {
            const auto s = pod<GpuSetBindGroup2Payload>(pk);
            if (cur_pipe == cpso->pipeline_id() && s.group_index == 0 && s.dynamic_offset_count == 1) {
                cur_dyn_offset = pod<uint32_t>(pk, sizeof(s));
            }
        } else if (pk.opcode == GpuOpcode::DispatchIndirect) {
            CHECK(cur_pipe == cpso->pipeline_id());
            dyn_offsets_at_indirect.push_back(cur_dyn_offset);
        }
    }
    CHECK(dyn_offsets_at_indirect.size() == 2);
    if (dyn_offsets_at_indirect.size() == 2) {
        // Re-binding after copy-in must preserve each command's 256-byte-spaced dynamic offset.
        CHECK(dyn_offsets_at_indirect[1] == dyn_offsets_at_indirect[0] + 256u);
    }
}

void test_execute_indirect_compute_redirect_with_st_spill() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, counting_options(4500), &states);

    constexpr uint32_t kRedirectTex = 340;
    constexpr uint32_t kSpillTex = 341;
    constexpr uint32_t kArgs = 440;
    constexpr uint64_t kCs = 0x9105ull;
    bridge::TextureInfo t_redir{pso::DxgiFormat::R16G16B16A16_FLOAT, 16, 16, 1, 1, 1, GpuTextureDimension::Dim2D,
                                false};
    t_redir.storage = true;
    device.register_texture(kRedirectTex, t_redir);
    bridge::TextureInfo t_spill{pso::DxgiFormat::R8G8B8A8_UNORM, 16, 16, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    t_spill.storage = true;
    device.register_texture(kSpillTex, t_spill);
    device.register_buffer(kArgs, 0x45000, 128);
    device.register_shader_module(kCs, 14);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    d3d::ViewDesc vd0{};
    vd0.format = static_cast<uint32_t>(t_redir.format);
    vd0.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kRedirectTex, 0, &vd0, heap->cpu_handle(0)) == d3d::Status::Ok);
    d3d::ViewDesc vd1{};
    vd1.format = static_cast<uint32_t>(t_spill.format);
    vd1.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kSpillTex, 0, &vd1, heap->cpu_handle(1)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 2;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group0;
    GpuBindGroupLayoutEntry g0_uav =
        layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                     static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly),
                     static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    g0_uav.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
    group0.bindings.push_back({g0_uav, join(0, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(group0);
    layout.st_spill = true;
    layout.st_spill_visibility = GpuShaderStageBits::Compute;
    bridge::LayoutBinding spill_lb{};
    spill_lb.entry = layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                                  static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly),
                                  static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    spill_lb.entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
    spill_lb.join = join(0, d3d::DescriptorRangeType::Uav, 1);
    layout.st_spill_entries.push_back(spill_lb);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc desc;
    desc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);

    bridge::IndirectExecution ie{};
    ie.kind = bridge::IndirectKind::Dispatch;
    ie.max_count = 1;
    ie.stride = 12;
    ie.args_buffer = kArgs;
    CHECK(list.ExecuteIndirect(ie));
    list.Close();

    CHECK(list.stats().indirect_skipped == 0);
    CHECK(list.stats().storage_views_converted == 1);
    CHECK(list.stats().storage_conversions == 2);
    CHECK(list.stats().st_spill_scatters == 1);

    const std::vector<Packet> p = decode(enc);
    uint32_t cur_pipe = 0;
    uint32_t cur_g3 = 0;
    size_t indirect_pos = p.size();
    uint32_t post_indirect_dispatches = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i].opcode == GpuOpcode::SetComputePipeline) {
            cur_pipe = pod<GpuSetComputePipelinePayload>(p[i]).pipeline_id;
        } else if (p[i].opcode == GpuOpcode::SetBindGroup2) {
            const auto s = pod<GpuSetBindGroup2Payload>(p[i]);
            if (cur_pipe == cpso->pipeline_id() && s.group_index == 3u) {
                cur_g3 = s.bind_group_id;
            }
        } else if (p[i].opcode == GpuOpcode::DispatchIndirect) {
            indirect_pos = i;
            CHECK(cur_pipe == cpso->pipeline_id());
            CHECK(cur_g3 != 0);  // group 3 (st_spill) preserved across copy-in rebind
        } else if (p[i].opcode == GpuOpcode::DispatchCompute && indirect_pos < p.size()) {
            ++post_indirect_dispatches;
        }
    }
    CHECK(indirect_pos < p.size());
    // After DispatchIndirect: st_spill scatter dispatch + StorageRedirect copy-out dispatch.
    CHECK(post_indirect_dispatches == 2u);
}

void test_cross_kind_descriptor_heap_slots_nulled() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts = counting_options(5000);
    opts.binding_arrays = true;
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kBufSrv = 501;
    constexpr uint32_t kBufUav = 502;
    constexpr uint32_t kTexSrv = 503;
    constexpr uint32_t kTexUav = 504;
    constexpr uint64_t kCs = 0x9201ull;

    device.register_buffer(kBufSrv, 0x50000, 1024);
    device.register_buffer(kBufUav, 0x51000, 1024);
    bridge::TextureInfo ti{pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    ti.storage = true;
    device.register_texture(kTexSrv, ti);
    device.register_texture(kTexUav, ti);
    device.register_shader_module(kCs, 20);

    // Heap layout (bindless-style reused slots):
    //   slot 0 (t0): Buffer SRV   -> bound to Texture layout slot (MISMATCH -> null TextureView)
    //   slot 1 (t1): Texture SRV  -> bound to Buffer ReadOnlyStorage layout slot (MISMATCH -> null Buffer)
    //   slot 2 (t2): Texture SRV  -> bound to Texture layout slot (MATCH -> kTexSrv)
    //   slot 3 (t3): Buffer SRV   -> bound to Buffer ReadOnlyStorage layout slot (MATCH -> kBufSrv)
    //   slot 4 (t4..t5): binding array of 2 Textures -> [Texture SRV, Buffer SRV]
    //   slot 6 (u0): Buffer UAV   -> bound to StorageTexture layout slot (MISMATCH -> null TextureView)
    //   slot 7 (u1): Texture UAV  -> bound to Buffer Storage layout slot (MISMATCH -> null Buffer)
    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 16, true);
    d3d::ViewDesc buf_vd{};
    buf_vd.dimension = d3d::ViewDimension::Buffer;
    buf_vd.structure_byte_stride = 16;
    buf_vd.num_elements = 16;
    d3d::ViewDesc tex_vd{};
    tex_vd.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
    tex_vd.dimension = d3d::ViewDimension::Texture2D;
    tex_vd.mip_levels = 1;

    CHECK(heaps.create_shader_resource_view(kBufSrv, &buf_vd, heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kTexSrv, &tex_vd, heap->cpu_handle(1)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kTexSrv, &tex_vd, heap->cpu_handle(2)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kBufSrv, &buf_vd, heap->cpu_handle(3)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kTexSrv, &tex_vd, heap->cpu_handle(4)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kBufSrv, &buf_vd, heap->cpu_handle(5)) == d3d::Status::Ok);
    CHECK(heaps.create_unordered_access_view(kBufUav, 0, &buf_vd, heap->cpu_handle(6)) == d3d::Status::Ok);
    CHECK(heaps.create_unordered_access_view(kTexUav, 0, &tex_vd, heap->cpu_handle(7)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    rs.flags = 0x400;  // CBV_SRV_UAV heap directly indexed (for bindless binding array)
    d3d::RootParameterDesc tbl_srv;
    tbl_srv.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc r_srv;
    r_srv.range_type = d3d::DescriptorRangeType::Srv;
    r_srv.num_descriptors = 6;
    tbl_srv.ranges.push_back(r_srv);
    rs.parameters.push_back(tbl_srv);

    d3d::RootParameterDesc tbl_uav;
    tbl_uav.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc r_uav;
    r_uav.range_type = d3d::DescriptorRangeType::Uav;
    r_uav.num_descriptors = 2;
    tbl_uav.ranges.push_back(r_uav);
    rs.parameters.push_back(tbl_uav);

    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    // binding 0: Texture layout <- t0 (Buffer SRV) -> expect null TextureView
    group.bindings.push_back({layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Texture,
                                           static_cast<uint8_t>(GpuTextureSampleType::Float),
                                           static_cast<uint8_t>(GpuTextureViewDimension::Dim2D)),
                              join(0, d3d::DescriptorRangeType::Srv, 0)});
    // binding 1: Buffer ReadOnlyStorage layout <- t1 (Texture SRV) -> expect null Buffer
    group.bindings.push_back({layout_entry(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                           static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage)),
                              join(1, d3d::DescriptorRangeType::Srv, 1)});
    // binding 2: Texture layout <- t2 (Texture SRV) -> expect kTexSrv
    group.bindings.push_back({layout_entry(2, GpuShaderStageBits::Compute, GpuBindingLayoutType::Texture,
                                           static_cast<uint8_t>(GpuTextureSampleType::Float),
                                           static_cast<uint8_t>(GpuTextureViewDimension::Dim2D)),
                              join(2, d3d::DescriptorRangeType::Srv, 2)});
    // binding 3: Buffer ReadOnlyStorage layout <- t3 (Buffer SRV) -> expect kBufSrv
    group.bindings.push_back({layout_entry(3, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                           static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage)),
                              join(3, d3d::DescriptorRangeType::Srv, 3)});
    // binding 4: Texture binding array[2] over bindless heap slots [0..1] = [Buffer SRV, Texture SRV]
    GpuBindGroupLayoutEntry arr_entry = layout_entry(4, GpuShaderStageBits::Compute, GpuBindingLayoutType::Texture,
                                                     static_cast<uint8_t>(GpuTextureSampleType::Float),
                                                     static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    arr_entry.binding_array_size = 2;
    d3d::ShaderBinding arr_join = join(4, d3d::DescriptorRangeType::Srv, 0);
    arr_join.heap = d3d::HeapAccess::Resource;
    arr_join.heap_index_source = d3d::HeapIndexSource::Constant;
    arr_join.heap_shift = 5;
    group.bindings.push_back({arr_entry, arr_join});
    // binding 5: StorageTexture layout <- u0 (Buffer UAV) -> expect null TextureView
    GpuBindGroupLayoutEntry st_entry = layout_entry(5, GpuShaderStageBits::Compute,
                                                    GpuBindingLayoutType::StorageTexture,
                                                    static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly),
                                                    static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    st_entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
    group.bindings.push_back({st_entry, join(5, d3d::DescriptorRangeType::Uav, 0)});
    // binding 6: Buffer Storage layout <- u1 (Texture UAV) -> expect null Buffer
    group.bindings.push_back({layout_entry(6, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                           static_cast<uint8_t>(GpuBufferBindingType::Storage)),
                              join(6, d3d::DescriptorRangeType::Uav, 1)});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc desc;
    desc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    CHECK(list.SetComputeRootDescriptorTable(1, heap->gpu_handle(6)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    CHECK((list.diagnostics() & bridge::BridgeDiag::NullBinding) != 0);
    CHECK(list.stats().dispatches == 1);

    std::vector<GpuBindGroupEntry2> bg_entries;
    for (const Packet& pk : decode(enc)) {
        if (pk.opcode == GpuOpcode::CreateBindGroup2) {
            const auto hdr = pod<GpuCreateBindGroup2Payload>(pk);
            bg_entries.clear();
            for (uint32_t i = 0; i < hdr.entry_count; ++i) {
                bg_entries.push_back(pod<GpuBindGroupEntry2>(pk, sizeof(hdr) + i * sizeof(GpuBindGroupEntry2)));
            }
        }
    }
    CHECK(bg_entries.size() == 8);
    if (bg_entries.size() == 8) {
        // binding 0: Buffer SRV in Texture slot -> null TextureView
        CHECK(bg_entries[0].binding == 0);
        CHECK(bg_entries[0].resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView));
        CHECK(bg_entries[0].resource_id == 0 && bg_entries[0].offset == 0 && bg_entries[0].size == 0);

        // binding 1: Texture SRV in Buffer slot -> null Buffer
        CHECK(bg_entries[1].binding == 1);
        CHECK(bg_entries[1].resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer));
        CHECK(bg_entries[1].resource_id == 0 && bg_entries[1].offset == 0 && bg_entries[1].size == 0);

        // binding 2: matched Texture SRV -> kTexSrv
        CHECK(bg_entries[2].binding == 2);
        CHECK(bg_entries[2].resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView));
        CHECK(bg_entries[2].resource_id == kTexSrv);

        // binding 3: matched Buffer SRV -> kBufSrv
        CHECK(bg_entries[3].binding == 3);
        CHECK(bg_entries[3].resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer));
        CHECK(bg_entries[3].resource_id == kBufSrv);

        // binding 4[0]: Buffer SRV in bindless Texture array slot 0 -> null TextureView
        CHECK(bg_entries[4].binding == 4 && bg_entries[4].array_index == 0);
        CHECK(bg_entries[4].resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView));
        CHECK(bg_entries[4].resource_id == 0);

        // binding 4[1]: matched Texture SRV in bindless Texture array slot 1 -> kTexSrv
        CHECK(bg_entries[5].binding == 4 && bg_entries[5].array_index == 1);
        CHECK(bg_entries[5].resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView));
        CHECK(bg_entries[5].resource_id == kTexSrv);

        // binding 5: Buffer UAV in StorageTexture slot -> null TextureView
        CHECK(bg_entries[6].binding == 5);
        CHECK(bg_entries[6].resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView));
        CHECK(bg_entries[6].resource_id == 0);

        // binding 6: Texture UAV in Buffer Storage slot -> null Buffer
        CHECK(bg_entries[7].binding == 6);
        CHECK(bg_entries[7].resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer));
        CHECK(bg_entries[7].resource_id == 0);
    }
}

}  // namespace

int main() {
    test_execute_indirect_compute_storage_redirect_format_conversion();
    test_execute_indirect_compute_render_copy_out_redirect();
    test_execute_indirect_compute_depth_twin_redirect();
    test_execute_indirect_compute_redirect_with_root_constants();
    test_execute_indirect_compute_redirect_with_st_spill();
    test_cross_kind_descriptor_heap_slots_nulled();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_state_bridge_indirect_redirects: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_state_bridge_indirect_redirects: all checks passed\n");
    return 0;
}
