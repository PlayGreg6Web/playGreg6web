// Unit tests for Wave 7B-2 (R21 P0 #3 + P1 #5, #2419):
// 1. Composite @group(3) runtime bindings for mesh PSOs (`ms_out` @binding(0) merged with
//    `ro_pack` @binding(5), `st_spill` @binding(6), etc.) without layout rejection or clobbering.
// 2. Relocation-home copy-in / copy-out + compute pipeline/group rebind + `flush_st_spill()`
//    around both direct `DispatchMesh` and `ExecuteIndirect(DispatchMesh)`.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/st_spill_bridge.h"
#include "gpu/state_bridge.h"

namespace {

using namespace playgta6;
namespace gpu = playgta6::gpu;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode_packets(const gpu::CommandEncoder& enc, size_t start_offset = 0) {
    std::vector<Packet> out;
    const uint8_t* data = enc.data();
    const size_t total = enc.size();
    size_t off = start_offset;
    while (off + sizeof(GpuPacketHeader) <= total) {
        GpuPacketHeader h{};
        std::memcpy(&h, data + off, sizeof(h));
        off += sizeof(h);
        CHECK(off + h.payload_bytes <= total);
        Packet pkt;
        pkt.opcode = static_cast<GpuOpcode>(h.opcode);
        pkt.payload.assign(data + off, data + off + h.payload_bytes);
        off += h.payload_bytes;
        out.push_back(std::move(pkt));
    }
    return out;
}

template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    CHECK(offset + sizeof(T) <= p.payload.size());
    T v{};
    std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    return v;
}

GpuBindGroupLayoutEntry make_layout_entry(uint32_t binding,
                                          uint32_t visibility,
                                          GpuBindingLayoutType type,
                                          uint8_t binding_type) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = visibility;
    e.type = static_cast<uint8_t>(type);
    e.binding_type = binding_type;
    return e;
}

d3d::ShaderBinding make_join(uint32_t binding,
                             d3d::DescriptorRangeType cls,
                             uint32_t reg,
                             bool root_constants = false) {
    d3d::ShaderBinding j{};
    j.binding = binding;
    j.register_class = cls;
    j.shader_register = reg;
    j.root_constants = root_constants;
    return j;
}

struct MeshTestFixture {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 10000;
    bridge::BridgeOptions options;
    std::unique_ptr<bridge::StateBridgeDevice> device;
    d3d::DescriptorHeap* srv_heap = nullptr;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::RootSignature root_sig;

    static constexpr uint32_t kRtvTex = 200;
    static constexpr uint32_t kBufCbv = 201;
    static constexpr uint32_t kBufSrv = 202;
    static constexpr uint32_t kBufArgs = 203;
    static constexpr uint32_t kTexSpill = 204;

    void init(const bridge::BridgeOptions& extra = {}) {
        options = extra;
        options.id_allocator = [this]() { return next_id++; };
        options.ro_pack_pool.initial_slab_bytes = 4096;
        options.ro_pack_pool.max_slab_bytes = 8192;
        options.ro_pack_pool.max_slabs = 2;
        options.ro_pack_pool.max_total_bytes = 16384;
        options.st_spill_pool.initial_slab_bytes = 4096;
        options.st_spill_pool.max_slab_bytes = 16384;
        options.st_spill_pool.max_slabs = 2;
        options.st_spill_pool.max_total_bytes = 32768;
        device = std::make_unique<bridge::StateBridgeDevice>(heaps, options, &states);

        d3d::DescriptorHeapDesc srv_desc{};
        srv_desc.type = d3d::DescriptorHeapType::CbvSrvUav;
        srv_desc.num_descriptors = 16;
        srv_desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
        CHECK(heaps.create_heap(srv_desc, &srv_heap) == d3d::Status::Ok);

        d3d::DescriptorHeapDesc rtv_desc{};
        rtv_desc.type = d3d::DescriptorHeapType::Rtv;
        rtv_desc.num_descriptors = 4;
        CHECK(heaps.create_heap(rtv_desc, &rtv_heap) == d3d::Status::Ok);

        // Root signature:
        // [0] DescriptorTable: CBV b0, SRV t0, UAV u0, UAV u1
        // [1] 4 root constants at b1
        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc tbl{};
        tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r_cbv{};
        r_cbv.range_type = d3d::DescriptorRangeType::Cbv;
        r_cbv.base_shader_register = 0;
        r_cbv.num_descriptors = 1;
        d3d::DescriptorRangeDesc r_srv{};
        r_srv.range_type = d3d::DescriptorRangeType::Srv;
        r_srv.base_shader_register = 0;
        r_srv.num_descriptors = 1;
        d3d::DescriptorRangeDesc r_uav{};
        r_uav.range_type = d3d::DescriptorRangeType::Uav;
        r_uav.base_shader_register = 0;
        r_uav.num_descriptors = 2;
        tbl.ranges = {r_cbv, r_srv, r_uav};

        d3d::RootParameterDesc rc{};
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.shader_register = 1;
        rc.num_32bit_values = 4;

        rsd.parameters = {tbl, rc};
        CHECK(d3d::RootSignature::build(rsd, &root_sig).ok());

        bridge::TextureInfo rtv_info{};
        rtv_info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
        rtv_info.width = 64;
        rtv_info.height = 64;
        rtv_info.render_target = true;
        device->register_texture(kRtvTex, rtv_info);
        d3d::ViewDesc rtv_view{};
        rtv_view.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
        rtv_view.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_render_target_view(kRtvTex, &rtv_view, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

        bridge::TextureInfo spill_info{};
        spill_info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
        spill_info.width = 8;
        spill_info.height = 8;
        spill_info.storage = true;
        spill_info.created_format = pso::WgpuTextureFormat::Rgba8Unorm;
        device->register_texture(kTexSpill, spill_info);

        device->register_buffer(kBufCbv, 0x100000ull, 512u);
        device->register_buffer(kBufSrv, 0x200000ull, 256u);
        device->register_buffer(kBufArgs, 0x300000ull, 4096u);

        d3d::ConstantBufferViewDesc cbv{0x100000ull, 256u};
        CHECK(heaps.create_constant_buffer_view(&cbv, srv_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::ViewDesc srv{};
        srv.dimension = d3d::ViewDimension::Buffer;
        srv.flags = d3d::BufferViewFlags::Raw;
        srv.first_element = 0;
        srv.num_elements = 16;
        CHECK(heaps.create_shader_resource_view(kBufSrv, &srv, srv_heap->cpu_handle(1)) == d3d::Status::Ok);

        d3d::ViewDesc uav_tex{};
        uav_tex.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
        uav_tex.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kTexSpill, 0, &uav_tex, srv_heap->cpu_handle(2)) == d3d::Status::Ok);
    }

    pso::D3D12GraphicsPsoDesc make_draw_desc(uint64_t draw_vs, uint64_t ps) const {
        pso::D3D12GraphicsPsoDesc d{};
        d.vs = draw_vs;
        d.ps = ps;
        d.root_signature_id = 1;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
        d.SampleDesc.Count = 1;
        d.PrimitiveTopologyType = pso::D3D12PrimitiveTopologyType::Triangle;
        return d;
    }

    void bind_graphics_root(bridge::CommandListBridge& list) const {
        d3d::DescriptorHeap* vis[] = {srv_heap};
        CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
        CHECK(list.SetGraphicsRootSignature(&root_sig) == d3d::Status::Ok);
        CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
        const uint32_t rc[4] = {1u, 2u, 3u, 4u};
        CHECK(list.SetGraphicsRoot32BitConstants(1, 4, rc, 0) == d3d::Status::Ok);
        const d3d::CpuDescriptorHandle rtv = rtv_heap->cpu_handle(0);
        list.OMSetRenderTargets(1, &rtv, false, nullptr);
    }
};

std::vector<bridge::LayoutBinding> make_ro_pack_entries(uint32_t vis) {
    std::vector<bridge::LayoutBinding> entries(2);
    entries[0].entry = make_layout_entry(0, vis, GpuBindingLayoutType::Buffer,
                                         static_cast<uint8_t>(GpuBufferBindingType::Uniform));
    entries[0].entry.min_binding_size = 64;
    entries[0].join = make_join(0, d3d::DescriptorRangeType::Cbv, 0);

    entries[1].entry = make_layout_entry(1, vis, GpuBindingLayoutType::Buffer,
                                         static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
    entries[1].join = make_join(1, d3d::DescriptorRangeType::Srv, 0);
    return entries;
}

std::vector<bridge::LayoutBinding> make_st_spill_entries() {
    std::vector<bridge::LayoutBinding> entries(1);
    entries[0].entry = make_layout_entry(0, GpuShaderStageBits::Compute,
                                         GpuBindingLayoutType::StorageTexture,
                                         static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly));
    entries[0].entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    entries[0].entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
    entries[0].join = make_join(0, d3d::DescriptorRangeType::Uav, 0);
    return entries;
}

// Helper: collect all CreateBindGroupLayout, CreatePipelineLayout, CreateBindGroup2 packets.
struct DecodedObjects {
    std::unordered_map<uint32_t, std::vector<GpuBindGroupLayoutEntry>> bgls;
    std::unordered_map<uint32_t, std::vector<uint32_t>> pls;
    std::unordered_map<uint32_t, std::pair<uint32_t, std::vector<GpuBindGroupEntry2>>> bgs;
    uint32_t mesh_output_buffer = 0;

    void scan(const std::vector<Packet>& pkts) {
        for (const Packet& p : pkts) {
            if (p.opcode == GpuOpcode::CreateBindGroupLayout) {
                const auto hdr = pod<GpuCreateBindGroupLayoutPayload>(p);
                std::vector<GpuBindGroupLayoutEntry> entries(hdr.entry_count);
                for (uint32_t i = 0; i < hdr.entry_count; ++i) {
                    entries[i] = pod<GpuBindGroupLayoutEntry>(
                        p, sizeof(hdr) + i * sizeof(GpuBindGroupLayoutEntry));
                }
                bgls[hdr.id] = std::move(entries);
            } else if (p.opcode == GpuOpcode::CreatePipelineLayout) {
                const auto hdr = pod<GpuCreatePipelineLayoutPayload>(p);
                std::vector<uint32_t> ids(hdr.bind_group_layout_count);
                for (uint32_t i = 0; i < hdr.bind_group_layout_count; ++i) {
                    ids[i] = pod<uint32_t>(p, sizeof(hdr) + i * sizeof(uint32_t));
                }
                pls[hdr.id] = std::move(ids);
            } else if (p.opcode == GpuOpcode::CreateBindGroup2) {
                const auto hdr = pod<GpuCreateBindGroup2Payload>(p);
                std::vector<GpuBindGroupEntry2> entries(hdr.entry_count);
                for (uint32_t i = 0; i < hdr.entry_count; ++i) {
                    entries[i] = pod<GpuBindGroupEntry2>(
                        p, sizeof(hdr) + i * sizeof(GpuBindGroupEntry2));
                }
                bgs[hdr.id] = {hdr.layout_id, std::move(entries)};
            } else if (p.opcode == GpuOpcode::CreateBuffer) {
                const auto buf = pod<GpuCreateBufferPayload>(p);
                if (buf.byte_size == bridge::kMeshOutputBytes && buf.usage_flags == GpuBufferUsage::Storage) {
                    mesh_output_buffer = buf.id;
                }
            }
        }
    }
};

// 1. MS uses ro_pack (@group(3) @binding(5)); PS uses no group 3.
//    Verifies layout acceptance (diagnostics == 0), composite MS group-3 BGL (b0 + b5),
//    and composite MS group-3 bind group bound before DispatchCompute (both b0 ms_out & b5 ro_pack).
void test_mesh_pso_ms_ro_pack_composite_group3() {
    MeshTestFixture fx;
    fx.init();

    const bridge::MeshOutputLayout out{64, 32, 12};
    const uint64_t ms_stage = bridge::mesh_compute_pack_key(0xA101ull);
    const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(out);
    constexpr uint64_t kPs = 0xB101ull;
    fx.device->register_shader_module(ms_stage, 101);
    fx.device->register_shader_module(draw_vs, 102);
    fx.device->register_shader_module(kPs, 103);

    bridge::PipelineLayoutDesc stage_layout{};
    bridge::GroupLayoutDesc g0{};
    g0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                             static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                           make_join(0, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true)});
    stage_layout.groups.push_back(g0);
    stage_layout.ro_pack = true;
    stage_layout.ro_pack_visibility = GpuShaderStageBits::Compute;
    stage_layout.ro_pack_entries = make_ro_pack_entries(GpuShaderStageBits::Compute);
    fx.device->register_pipeline_layout(ms_stage, 0, stage_layout);

    bridge::PipelineLayoutDesc draw_layout{};
    bridge::GroupLayoutDesc dg0{};
    dg0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                            make_join(0, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true)});
    draw_layout.groups.push_back(dg0);
    fx.device->register_pipeline_layout(draw_vs, kPs, draw_layout);

    auto mesh = fx.device->create_mesh_pipeline_state(fx.make_draw_desc(draw_vs, kPs), ms_stage, out, &fx.root_sig);
    CHECK(mesh != nullptr);
    CHECK(mesh->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(*fx.device, enc);
    fx.bind_graphics_root(list);
    list.SetMeshPipelineState(mesh.get());
    CHECK(list.DispatchMesh(2, 1, 1));
    list.Close();

    const std::vector<Packet> pkts = decode_packets(enc);
    DecodedObjects objs;
    objs.scan(pkts);
    CHECK(objs.mesh_output_buffer != 0);

    // Find the mesh compute pipeline creation (cs_module_id == 101) and its dispatch.
    uint32_t ms_pipe = 0;
    uint32_t ms_pl = 0;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::CreateComputePipeline2) {
            const auto cp = pod<GpuCreateComputePipeline2Payload>(p);
            if (cp.cs_module_id == 101) {
                ms_pipe = cp.id;
                ms_pl = cp.pipeline_layout_id;
            }
        }
    }
    CHECK(ms_pipe != 0 && ms_pl != 0);
    CHECK(objs.pls.count(ms_pl) == 1 && objs.pls[ms_pl].size() == 4);
    const uint32_t ms_g3_bgl = objs.pls[ms_pl][bridge::kMeshOutputGroup];
    CHECK(objs.bgls.count(ms_g3_bgl) == 1);
    const auto& g3_entries = objs.bgls[ms_g3_bgl];
    CHECK(g3_entries.size() == 2);
    CHECK(g3_entries[0].binding == 0 &&
          g3_entries[0].visibility == GpuShaderStageBits::Compute &&
          g3_entries[0].binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage));
    CHECK(g3_entries[1].binding == gpu::ro_pack::kBindBuffer &&
          g3_entries[1].visibility == GpuShaderStageBits::Compute &&
          g3_entries[1].binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));

    // Find the MS DispatchCompute (while ms_pipe is bound) and inspect @group(3).
    uint32_t cur_pipe = 0;
    uint32_t bound_g3 = 0;
    bool saw_ms_dispatch = false;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::SetComputePipeline) {
            cur_pipe = pod<GpuSetComputePipelinePayload>(p).pipeline_id;
        } else if (p.opcode == GpuOpcode::SetBindGroup2) {
            const auto s = pod<GpuSetBindGroup2Payload>(p);
            if (s.group_index == bridge::kMeshOutputGroup) {
                bound_g3 = s.bind_group_id;
            }
        } else if (p.opcode == GpuOpcode::DispatchCompute && cur_pipe == ms_pipe) {
            saw_ms_dispatch = true;
            CHECK(bound_g3 != 0 && objs.bgs.count(bound_g3) == 1);
            const auto& [layout_id, entries] = objs.bgs[bound_g3];
            CHECK(layout_id == ms_g3_bgl);
            CHECK(entries.size() == 2);
            CHECK(entries[0].binding == 0 && entries[0].resource_id == objs.mesh_output_buffer);
            CHECK(entries[1].binding == gpu::ro_pack::kBindBuffer && entries[1].resource_id != 0 &&
                  entries[1].resource_id != objs.mesh_output_buffer && entries[1].size > 0);
        }
    }
    CHECK(saw_ms_dispatch);
    CHECK(list.stats().ro_pack_dispatches == 1);
    CHECK(list.stats().mesh_dispatches == 1);
    CHECK(list.stats().draws == 1);
}

// 2. Paired PS uses ro_pack (@group(3) @binding(5)); MS uses plain ms_out.
//    Verifies draw layout acceptance, composite draw group-3 BGL (b0 Vertex + b5 Fragment),
//    and composite bind group bound before Draw without clobbering ro_pack.
void test_mesh_pso_ps_ro_pack_composite_group3() {
    MeshTestFixture fx;
    fx.init();

    const bridge::MeshOutputLayout out{64, 32, 12};
    const uint64_t ms_stage = bridge::mesh_compute_pack_key(0xA202ull);
    const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(out);
    constexpr uint64_t kPs = 0xB202ull;
    fx.device->register_shader_module(ms_stage, 201);
    fx.device->register_shader_module(draw_vs, 202);
    fx.device->register_shader_module(kPs, 203);

    bridge::PipelineLayoutDesc stage_layout{};
    bridge::GroupLayoutDesc sg0{};
    sg0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                            make_join(0, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true)});
    stage_layout.groups.push_back(sg0);
    fx.device->register_pipeline_layout(ms_stage, 0, stage_layout);

    bridge::PipelineLayoutDesc draw_layout{};
    bridge::GroupLayoutDesc dg0{};
    dg0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                            make_join(0, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true)});
    draw_layout.groups.push_back(dg0);
    draw_layout.ro_pack = true;
    draw_layout.ro_pack_visibility = GpuShaderStageBits::Fragment;
    draw_layout.ro_pack_entries = make_ro_pack_entries(GpuShaderStageBits::Fragment);
    fx.device->register_pipeline_layout(draw_vs, kPs, draw_layout);

    auto mesh = fx.device->create_mesh_pipeline_state(fx.make_draw_desc(draw_vs, kPs), ms_stage, out, &fx.root_sig);
    CHECK(mesh != nullptr);
    CHECK(mesh->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(*fx.device, enc);
    fx.bind_graphics_root(list);
    list.SetMeshPipelineState(mesh.get());
    CHECK(list.DispatchMesh(3, 1, 1));
    list.Close();

    const std::vector<Packet> pkts = decode_packets(enc);
    DecodedObjects objs;
    objs.scan(pkts);
    CHECK(objs.mesh_output_buffer != 0);

    uint32_t draw_pl = 0;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::CreateRenderPipeline2) {
            const auto rp = pod<GpuCreateRenderPipeline2Payload>(p);
            if (rp.vs_module_id == 202 && rp.fs_module_id == 203) {
                draw_pl = rp.pipeline_layout_id;
            }
        }
    }
    CHECK(draw_pl != 0);
    CHECK(objs.pls.count(draw_pl) == 1 && objs.pls[draw_pl].size() == 4);
    const uint32_t draw_g3_bgl = objs.pls[draw_pl][bridge::kMeshOutputGroup];
    CHECK(objs.bgls.count(draw_g3_bgl) == 1);
    const auto& g3_entries = objs.bgls[draw_g3_bgl];
    CHECK(g3_entries.size() == 2);
    CHECK(g3_entries[0].binding == 0 &&
          g3_entries[0].visibility == GpuShaderStageBits::Vertex &&
          g3_entries[0].binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
    CHECK(g3_entries[1].binding == gpu::ro_pack::kBindBuffer &&
          g3_entries[1].visibility == GpuShaderStageBits::Fragment &&
          g3_entries[1].binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));

    // Verify Draw binds the composite group-3 bind group inside the render pass, and no compute
    // dispatch occurs while the render pass is open.
    bool in_render_pass = false;
    uint32_t bound_g3 = 0;
    bool saw_draw = false;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::BeginRenderPass) {
            in_render_pass = true;
            bound_g3 = 0;
        } else if (p.opcode == GpuOpcode::EndRenderPass) {
            in_render_pass = false;
        } else if (p.opcode == GpuOpcode::DispatchCompute) {
            CHECK(!in_render_pass);
        } else if (p.opcode == GpuOpcode::SetBindGroup2) {
            const auto s = pod<GpuSetBindGroup2Payload>(p);
            if (s.group_index == bridge::kMeshOutputGroup) {
                bound_g3 = s.bind_group_id;
            }
        } else if (p.opcode == GpuOpcode::Draw) {
            saw_draw = true;
            CHECK(in_render_pass);
            CHECK(bound_g3 != 0 && objs.bgs.count(bound_g3) == 1);
            const auto& [layout_id, entries] = objs.bgs[bound_g3];
            CHECK(layout_id == draw_g3_bgl);
            CHECK(entries.size() == 2);
            CHECK(entries[0].binding == 0 && entries[0].resource_id == objs.mesh_output_buffer);
            CHECK(entries[1].binding == gpu::ro_pack::kBindBuffer && entries[1].resource_id != 0 &&
                  entries[1].resource_id != objs.mesh_output_buffer && entries[1].size > 0);
        }
    }
    CHECK(saw_draw);
    CHECK(list.stats().ro_pack_dispatches == 1);
    CHECK(list.stats().mesh_dispatches == 1);
}

// 3. Combined MS (ro_pack + st_spill) + PS (ro_pack) AND rejection of 4-group user-owned layout.
void test_mesh_pso_ms_ro_pack_st_spill_and_user_group3_rejected() {
    MeshTestFixture fx;
    fx.init();

    const bridge::MeshOutputLayout out{64, 32, 12};
    const uint64_t ms_stage = bridge::mesh_compute_pack_key(0xA303ull);
    const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(out);
    constexpr uint64_t kPs = 0xB303ull;
    fx.device->register_shader_module(ms_stage, 301);
    fx.device->register_shader_module(draw_vs, 302);
    fx.device->register_shader_module(kPs, 303);

    bridge::PipelineLayoutDesc stage_layout{};
    bridge::GroupLayoutDesc sg0{};
    sg0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                            make_join(0, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true)});
    stage_layout.groups.push_back(sg0);
    stage_layout.ro_pack = true;
    stage_layout.ro_pack_visibility = GpuShaderStageBits::Compute;
    stage_layout.ro_pack_entries = make_ro_pack_entries(GpuShaderStageBits::Compute);
    stage_layout.st_spill = true;
    stage_layout.st_spill_visibility = GpuShaderStageBits::Compute;
    stage_layout.st_spill_entries = make_st_spill_entries();
    fx.device->register_pipeline_layout(ms_stage, 0, stage_layout);

    bridge::PipelineLayoutDesc draw_layout{};
    bridge::GroupLayoutDesc dg0{};
    dg0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                            make_join(0, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true)});
    draw_layout.groups.push_back(dg0);
    draw_layout.ro_pack = true;
    draw_layout.ro_pack_visibility = GpuShaderStageBits::Fragment;
    draw_layout.ro_pack_entries = make_ro_pack_entries(GpuShaderStageBits::Fragment);
    fx.device->register_pipeline_layout(draw_vs, kPs, draw_layout);

    auto mesh = fx.device->create_mesh_pipeline_state(fx.make_draw_desc(draw_vs, kPs), ms_stage, out, &fx.root_sig);
    CHECK(mesh != nullptr && mesh->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(*fx.device, enc);
    fx.bind_graphics_root(list);
    list.SetMeshPipelineState(mesh.get());
    CHECK(list.DispatchMesh(1, 1, 1));
    list.Close();

    const std::vector<Packet> pkts = decode_packets(enc);
    DecodedObjects objs;
    objs.scan(pkts);
    CHECK(objs.mesh_output_buffer != 0);

    uint32_t ms_pipe = 0, ms_pl = 0;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::CreateComputePipeline2) {
            const auto cp = pod<GpuCreateComputePipeline2Payload>(p);
            if (cp.cs_module_id == 301) {
                ms_pipe = cp.id;
                ms_pl = cp.pipeline_layout_id;
            }
        }
    }
    CHECK(ms_pipe != 0 && ms_pl != 0);
    const uint32_t ms_g3_bgl = objs.pls[ms_pl][bridge::kMeshOutputGroup];
    CHECK(objs.bgls[ms_g3_bgl].size() == 3);
    CHECK(objs.bgls[ms_g3_bgl][0].binding == 0);
    CHECK(objs.bgls[ms_g3_bgl][1].binding == gpu::ro_pack::kBindBuffer);
    CHECK(objs.bgls[ms_g3_bgl][2].binding == gpu::st_spill::kBindBuffer);

    // Verify flush_st_spill ran (st_spill_scatters >= 1) and both ro_pack dispatches ran (MS + PS).
    CHECK(list.stats().ro_pack_dispatches == 2);
    CHECK(list.stats().st_spill_dispatches == 1);
    CHECK(list.stats().st_spill_scatters >= 1);
    CHECK(list.stats().mesh_dispatches == 1);

    // User-owned group 3 (4 user groups, runtime_owned == false) MUST still be rejected.
    constexpr uint64_t kBadPs = 0xB399ull;
    fx.device->register_shader_module(kBadPs, 399);
    bridge::PipelineLayoutDesc bad_draw{};
    for (int i = 0; i < 4; ++i) {
        bad_draw.groups.push_back(bridge::GroupLayoutDesc{});
    }
    fx.device->register_pipeline_layout(draw_vs, kBadPs, bad_draw);
    auto rejected = fx.device->create_mesh_pipeline_state(fx.make_draw_desc(draw_vs, kBadPs), ms_stage, out, &fx.root_sig);
    CHECK(rejected != nullptr && (rejected->diagnostics() & bridge::BridgeDiag::MissingPipelineLayout) != 0);
}

// 4 & 5. Relocation-home copy-in / copy-out + rebind around BOTH DispatchMesh AND ExecuteIndirect(DispatchMesh).
void test_mesh_relocation_home_copies_direct_and_indirect() {
    constexpr uint32_t kRealRead = 501;
    constexpr uint32_t kHomeRead = 502;
    constexpr uint32_t kRealWrite = 503;
    constexpr uint32_t kHomeWrite = 504;
    constexpr uint64_t kRealReadVa = 0x500000ull;
    constexpr uint64_t kHomeReadVa = 0x600000ull;
    constexpr uint64_t kRealWriteVa = 0x700000ull;
    constexpr uint64_t kHomeWriteVa = 0x800000ull;
    constexpr uint64_t kHomeOff = 512ull;
    constexpr uint64_t kViewBytes = 128ull;

    bridge::BridgeOptions opts{};
    opts.relocation_home = [](uint32_t id) { return id == kHomeRead || id == kHomeWrite; };
    opts.storage_home_range = [](uint32_t id, uint64_t offset, uint64_t* va, uint64_t* size) {
        if (offset != kHomeOff) {
            return false;
        }
        if (id == kHomeRead) {
            *va = kRealReadVa + 0x40ull;
            *size = kViewBytes;
            return true;
        }
        if (id == kHomeWrite) {
            *va = kRealWriteVa + 0x80ull;
            *size = kViewBytes;
            return true;
        }
        return false;
    };

    MeshTestFixture fx;
    fx.init(opts);
    fx.device->register_buffer(kRealRead, kRealReadVa, 4096u);
    fx.device->register_buffer(kHomeRead, kHomeReadVa, 4096u);
    fx.device->register_buffer(kRealWrite, kRealWriteVa, 4096u);
    fx.device->register_buffer(kHomeWrite, kHomeWriteVa, 4096u);

    // Slot 1 (t0): read-only storage view pointing at relocated kHomeRead at kHomeOff.
    d3d::ViewDesc srv_home{};
    srv_home.dimension = d3d::ViewDimension::Buffer;
    srv_home.first_element = kHomeOff / 4u;
    srv_home.num_elements = kViewBytes / 4u;
    srv_home.structure_byte_stride = 4u;
    CHECK(fx.heaps.create_shader_resource_view(kHomeRead, &srv_home, fx.srv_heap->cpu_handle(1)) == d3d::Status::Ok);

    // Slot 2 (u0): writable storage view pointing at relocated kHomeWrite at kHomeOff.
    d3d::ViewDesc uav_home{};
    uav_home.dimension = d3d::ViewDimension::Buffer;
    uav_home.first_element = kHomeOff / 4u;
    uav_home.num_elements = kViewBytes / 4u;
    uav_home.structure_byte_stride = 4u;
    CHECK(fx.heaps.create_unordered_access_view(kHomeWrite, 0, &uav_home, fx.srv_heap->cpu_handle(2)) ==
          d3d::Status::Ok);

    const bridge::MeshOutputLayout out{64, 32, 12};
    const uint64_t ms_stage = bridge::mesh_compute_pack_key(0xA404ull);
    const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(out);
    constexpr uint64_t kPs = 0xB404ull;
    fx.device->register_shader_module(ms_stage, 401);
    fx.device->register_shader_module(draw_vs, 402);
    fx.device->register_shader_module(kPs, 403);

    bridge::PipelineLayoutDesc stage_layout{};
    bridge::GroupLayoutDesc sg0{};
    sg0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage)),
                            make_join(0, d3d::DescriptorRangeType::Srv, 0)});
    sg0.bindings.push_back({make_layout_entry(1, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::Storage)),
                            make_join(1, d3d::DescriptorRangeType::Uav, 0)});
    stage_layout.groups.push_back(sg0);
    fx.device->register_pipeline_layout(ms_stage, 0, stage_layout);

    bridge::PipelineLayoutDesc draw_layout{};
    bridge::GroupLayoutDesc dg0{};
    dg0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Buffer,
                                              static_cast<uint8_t>(GpuBufferBindingType::Uniform)),
                            make_join(0, d3d::DescriptorRangeType::Cbv, 1, /*root_constants=*/true)});
    draw_layout.groups.push_back(dg0);
    fx.device->register_pipeline_layout(draw_vs, kPs, draw_layout);

    auto mesh = fx.device->create_mesh_pipeline_state(fx.make_draw_desc(draw_vs, kPs), ms_stage, out, &fx.root_sig);
    CHECK(mesh != nullptr && mesh->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(*fx.device, enc);
    fx.bind_graphics_root(list);
    list.SetMeshPipelineState(mesh.get());

    // --- Direct DispatchMesh ---
    CHECK(list.DispatchMesh(2, 1, 1));
    const size_t after_direct = enc.size();
    CHECK(list.stats().home_writebacks == 1);
    CHECK(list.stats().home_writeback_bytes == kViewBytes);

    // --- ExecuteIndirect(DispatchMesh) with 2 commands ---
    bridge::IndirectExecution ie{};
    ie.kind = bridge::IndirectKind::DispatchMesh;
    ie.max_count = 2;
    ie.stride = 16;
    ie.args_buffer = MeshTestFixture::kBufArgs;
    ie.args_offset = 0;
    CHECK(list.ExecuteIndirect(ie));
    list.Close();

    CHECK(list.stats().home_writebacks == 3);  // 1 direct + 2 indirect
    CHECK(list.stats().home_writeback_bytes == 3 * kViewBytes);
    CHECK(list.stats().mesh_dispatches == 3);

    const std::vector<Packet> all_pkts = decode_packets(enc);
    DecodedObjects objs;
    objs.scan(all_pkts);

    uint32_t ms_pipe = 0;
    for (const Packet& p : all_pkts) {
        if (p.opcode == GpuOpcode::CreateComputePipeline2 &&
            pod<GpuCreateComputePipeline2Payload>(p).cs_module_id == 401) {
            ms_pipe = pod<GpuCreateComputePipeline2Payload>(p).id;
        }
    }
    CHECK(ms_pipe != 0);

    // Helper: inspect copy dispatch direction (src -> dst) from bound group 0 of copy pass.
    auto classify_copy = [&](uint32_t bg_id) -> std::pair<uint32_t, uint32_t> {
        const auto it = objs.bgs.find(bg_id);
        if (it == objs.bgs.end() || it->second.second.size() != 3) {
            return {0u, 0u};
        }
        return {it->second.second[1].resource_id, it->second.second[2].resource_id};
    };

    // Inspect direct DispatchMesh stream segment (up to first Draw).
    {
        uint32_t cur_pipe = 0;
        uint32_t bound_g0 = 0;
        uint32_t bound_g3 = 0;
        bool saw_read_in = false;
        bool saw_write_in = false;
        bool saw_ms = false;
        bool saw_write_out = false;
        bool saw_draw = false;
        for (const Packet& p : all_pkts) {
            if (p.opcode == GpuOpcode::SetComputePipeline) {
                cur_pipe = pod<GpuSetComputePipelinePayload>(p).pipeline_id;
            } else if (p.opcode == GpuOpcode::SetBindGroup2) {
                const auto s = pod<GpuSetBindGroup2Payload>(p);
                if (s.group_index == 0) bound_g0 = s.bind_group_id;
                if (s.group_index == bridge::kMeshOutputGroup) bound_g3 = s.bind_group_id;
            } else if (p.opcode == GpuOpcode::DispatchCompute) {
                if (cur_pipe == ms_pipe) {
                    CHECK(saw_read_in && saw_write_in && !saw_write_out);
                    CHECK(bound_g3 != 0);
                    saw_ms = true;
                } else {
                    const auto [src, dst] = classify_copy(bound_g0);
                    if (src == kRealRead && dst == kHomeRead) {
                        CHECK(!saw_ms);
                        saw_read_in = true;
                    } else if (src == kRealWrite && dst == kHomeWrite) {
                        CHECK(!saw_ms);
                        saw_write_in = true;
                    } else if (src == kHomeWrite && dst == kRealWrite) {
                        CHECK(saw_ms && !saw_draw);
                        saw_write_out = true;
                    }
                }
            } else if (p.opcode == GpuOpcode::Draw) {
                CHECK(saw_ms && saw_write_out);
                saw_draw = true;
                break;
            }
        }
        CHECK(saw_read_in && saw_write_in && saw_ms && saw_write_out && saw_draw);
    }

    // Inspect ExecuteIndirect(DispatchMesh) segment (packets after after_direct).
    {
        const std::vector<Packet> ind_pkts = decode_packets(enc, after_direct);
        uint32_t cur_pipe = 0;
        uint32_t bound_g0 = 0;
        uint32_t bound_g3 = 0;
        uint32_t indirect_cmd_index = 0;
        bool cmd_read_in = false;
        bool cmd_write_in = false;
        bool cmd_dispatched = false;
        bool cmd_write_out = false;
        for (const Packet& p : ind_pkts) {
            if (p.opcode == GpuOpcode::SetComputePipeline) {
                cur_pipe = pod<GpuSetComputePipelinePayload>(p).pipeline_id;
            } else if (p.opcode == GpuOpcode::SetBindGroup2) {
                const auto s = pod<GpuSetBindGroup2Payload>(p);
                if (s.group_index == 0) bound_g0 = s.bind_group_id;
                if (s.group_index == bridge::kMeshOutputGroup) bound_g3 = s.bind_group_id;
            } else if (p.opcode == GpuOpcode::DispatchCompute && cur_pipe != ms_pipe) {
                const auto [src, dst] = classify_copy(bound_g0);
                if (src == kRealRead && dst == kHomeRead) {
                    cmd_read_in = true;
                } else if (src == kRealWrite && dst == kHomeWrite) {
                    cmd_write_in = true;
                } else if (src == kHomeWrite && dst == kRealWrite) {
                    CHECK(cmd_dispatched);
                    cmd_write_out = true;
                }
            } else if (p.opcode == GpuOpcode::DispatchIndirect) {
                CHECK(cur_pipe == ms_pipe);
                CHECK(bound_g3 != 0);
                CHECK(cmd_read_in && cmd_write_in && !cmd_write_out);
                cmd_dispatched = true;
            } else if (p.opcode == GpuOpcode::DrawIndirect) {
                CHECK(cmd_dispatched && cmd_write_out);
                ++indirect_cmd_index;
                cmd_read_in = false;
                cmd_write_in = false;
                cmd_dispatched = false;
                cmd_write_out = false;
            }
        }
        CHECK(indirect_cmd_index == 2);
    }
}

}  // namespace

int main() {
    test_mesh_pso_ms_ro_pack_composite_group3();
    test_mesh_pso_ps_ro_pack_composite_group3();
    test_mesh_pso_ms_ro_pack_st_spill_and_user_group3_rejected();
    test_mesh_relocation_home_copies_direct_and_indirect();
    std::cout << "test_mesh_group3_and_home_copies: PASS\n";
    return 0;
}
